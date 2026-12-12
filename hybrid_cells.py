# %% [markdown]
# ### Этап 9c. Гибридная модель: XLM-RoBERTa + BiLSTM + TF-IDF
#
# Схема: `xlm-roberta-base` (контекстные эмбеддинги токенов) -> `BiLSTM` -> masked mean + max pooling,
# плюс вектор `<s>` (аналог `[CLS]`) и сжатый `TF-IDF` (TruncatedSVD, 300 компонент, обучен только на `train`) ->
# MLP -> 5 классов. Энкодер дообучается с маленьким lr, BiLSTM и голова — с большим.
# Выбор чекпоинта по `val Macro-F1`, `test` — только в конце.
#
# **Зачем гибрид:** XLM-R даёт контекст и устойчивость к код-свитчингу, BiLSTM дополнительно учитывает
# порядок слов (контрастные отзывы с «бірақ/но»), TF-IDF-ветка приносит явные ключевые n-граммы
# («екі жұлдыз», «үш жұлдыз», «бірақ») — самые сильные признаки редких классов 2–4 у LinearSVC.
#
# Ячейку запускать сразу после Этапа 9b. Базовую модель можно сменить (`HYB_BASE = "kaz"` — в ~25 раз быстрее).

# %%
from transformers import AutoModel
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

HYB_CONFIGS = {
    "xlmr": dict(name=XLMR_NAME, tok=xlmr_tok, max_len=MAX_LEN_XLMR, lr_enc=2e-5, bs=32, epochs=6,
                 ref_name="XLM-R val", ref_f1=xlmr_run["best_f1"]),
    "kaz": dict(name=KAZ_NAME, tok=kaz_tok, max_len=MAX_LEN_KAZ, lr_enc=3e-5, bs=32, epochs=5,
                ref_name="kaz-roberta val", ref_f1=kaz_run["best_f1"]),
}
HYB_BASE = "xlmr"
cfg = HYB_CONFIGS[HYB_BASE]
HYB_TOK, HYB_MAX_LEN = cfg["tok"], cfg["max_len"]
HYB_LABEL = f"Hybrid: {'XLM-R' if HYB_BASE == 'xlmr' else 'kaz-roberta'}+BiLSTM+TF-IDF"

USE_TFIDF = True          # False -> чистый трансформер + BiLSTM (для абляции)
SVD_DIM = 300
PATIENCE_HYB = 2
LR_HEAD = 1e-3

# Освобождаем GPU под обучение: модели Этапа 9 временно уезжают на CPU (вернём после обучения)
xlmr_model.to("cpu"); kaz_model.to("cpu")
free_gpu()

# --- 1. TF-IDF ветка: тот же векторизатор, что у лучшего LinearSVC, SVD обучается только на train
tfidf_vec = best_linear["TF-IDF + LinearSVC"]["vec"]
if USE_TFIDF:
    svd = TruncatedSVD(n_components=SVD_DIM, random_state=RANDOM_SEED)
    feat_scaler = StandardScaler()

    def tfidf_feats(texts, fit=False):
        X = tfidf_vec.transform(prep_texts(list(texts), best_prep_col))
        Z = svd.fit_transform(X) if fit else svd.transform(X)
        Z = feat_scaler.fit_transform(Z) if fit else feat_scaler.transform(Z)
        return Z.astype(np.float32)

    F_tr = tfidf_feats(train_df.text_clean, fit=True)
    F_va, F_te = tfidf_feats(val_df.text_clean), tfidf_feats(test_df.text_clean)
    print(f"TF-IDF -> SVD({SVD_DIM}): объяснённая дисперсия {svd.explained_variance_ratio_.sum():.2%}")
else:
    F_tr = np.zeros((len(train_df), 0), np.float32)
    F_va = np.zeros((len(val_df), 0), np.float32)
    F_te = np.zeros((len(test_df), 0), np.float32)


# --- 2. Даталоадер: токены + TF-IDF признаки + метка (динамический паддинг)
def hyb_loader(texts, feats, labels, bs, shuffle=False):
    enc = HYB_TOK(hf_text(texts), truncation=True, max_length=HYB_MAX_LEN)
    items = list(zip(enc["input_ids"], enc["attention_mask"], feats, np.asarray(labels)))

    def collate(batch):
        ids, am, f, y = zip(*batch)
        pad = HYB_TOK.pad({"input_ids": list(ids), "attention_mask": list(am)}, return_tensors="pt")
        return (pad["input_ids"], pad["attention_mask"],
                torch.from_numpy(np.stack(f)), torch.tensor(np.array(y), dtype=torch.long))

    return DataLoader(items, batch_size=bs, shuffle=shuffle, collate_fn=collate)


# --- 3. Модель
class TransformerBiLSTM(nn.Module):
    def __init__(self, name, n_cls=5, lstm_hid=256, extra_dim=0, dropout=0.3):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name, add_pooling_layer=False)
        H = self.encoder.config.hidden_size
        self.lstm = nn.LSTM(H, lstm_hid, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        in_dim = 4 * lstm_hid + H + extra_dim          # mean + max (BiLSTM) + <s>/[CLS] + TF-IDF
        self.head = nn.Sequential(nn.Linear(in_dim, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, n_cls))

    def forward(self, input_ids, attention_mask, extra):
        hs = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        cls_vec = hs[:, 0].float()
        lengths = attention_mask.sum(1).clamp(min=1)
        with torch.autocast("cuda", enabled=False):   # LSTM считаем в float32 (стабильно для bf16/fp16)
            packed = pack_padded_sequence(hs.float(), lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = self.lstm(packed)
            out, _ = pad_packed_sequence(out, batch_first=True, total_length=hs.size(1))
            m = attention_mask.unsqueeze(-1).bool()
            mean_pool = (out * m).sum(1) / m.sum(1).clamp(min=1)
            max_pool = out.masked_fill(~m, -1e4).max(1).values
            z = torch.cat([mean_pool, max_pool, cls_vec, extra.float()], 1)
            return self.head(self.drop(z))


@torch.no_grad()
def hyb_probs(model, loader):
    model.eval()
    out = []
    for ids, am, f, _ in loader:
        with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=CUDA):
            out.append(torch.softmax(model(ids.to(DEVICE), am.to(DEVICE), f.to(DEVICE)).float(), -1).cpu())
    return torch.cat(out).numpy()


# --- 4. Обучение
set_seed()
EPOCHS_HYB, BS_HYB = cfg["epochs"], cfg["bs"]
tr_dl = hyb_loader(train_df.text_clean, F_tr, train_df.label_5, BS_HYB, shuffle=True)
va_dl = hyb_loader(val_df.text_clean, F_va, val_df.label_5, BS_HYB * 2)
te_dl = hyb_loader(test_df.text_clean, F_te, test_df.label_5, BS_HYB * 2)

hyb_model = TransformerBiLSTM(cfg["name"], extra_dim=F_tr.shape[1]).to(DEVICE)
enc_params = list(hyb_model.encoder.parameters())
enc_ids = {id(p) for p in enc_params}
head_params = [p for p in hyb_model.parameters() if id(p) not in enc_ids]
opt = torch.optim.AdamW([{"params": enc_params, "lr": cfg["lr_enc"]},
                         {"params": head_params, "lr": LR_HEAD}], weight_decay=0.01)
steps = len(tr_dl) * EPOCHS_HYB
sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
crit = nn.CrossEntropyLoss(weight=class_weights(train_df.label_5, power=0.4))
scaler_amp = torch.amp.GradScaler("cuda", enabled=CUDA and not USE_BF16)
y_va = val_df.label_5.values
hyb_hist, best_hyb_f1, best_ep, bad, t0 = defaultdict(list), -1.0, 0, 0, time.time()
print(f"{HYB_LABEL}: max_length={HYB_MAX_LEN}, до {EPOCHS_HYB} эпох, батчей в эпохе {len(tr_dl)}")

for ep in range(1, EPOCHS_HYB + 1):
    hyb_model.train()
    tot = 0.0
    for ids, am, f, y in tqdm(tr_dl, desc=f"Hybrid {ep}/{EPOCHS_HYB}", leave=False):
        ids, am, f, y = ids.to(DEVICE), am.to(DEVICE), f.to(DEVICE), y.to(DEVICE)
        with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=CUDA):
            loss = crit(hyb_model(ids, am, f).float(), y)
        opt.zero_grad()
        scaler_amp.scale(loss).backward(); scaler_amp.unscale_(opt)
        nn.utils.clip_grad_norm_(hyb_model.parameters(), 1.0)
        scaler_amp.step(opt); scaler_amp.update(); sched.step()
        tot += loss.item() * len(y)
    p_va = hyb_probs(hyb_model, va_dl)
    hyb_hist["train_loss"].append(tot / len(train_df))
    hyb_hist["val_loss"].append(float(nn.functional.nll_loss(torch.log(torch.from_numpy(p_va) + 1e-9),
                                                             torch.tensor(y_va))))
    hyb_hist["val_f1"].append(f1_score(y_va, p_va.argmax(1), average="macro"))
    print(f"Hybrid {ep}/{EPOCHS_HYB} | train_loss={hyb_hist['train_loss'][-1]:.4f} | "
          f"val_loss={hyb_hist['val_loss'][-1]:.4f} | val_Macro-F1={hyb_hist['val_f1'][-1]:.4f} "
          f"| {time.time() - t0:.0f} сек")
    if hyb_hist["val_f1"][-1] > best_hyb_f1:
        best_hyb_f1, best_ep, bad = hyb_hist["val_f1"][-1], ep, 0
        torch.save(hyb_model.state_dict(), "artifacts/best_hybrid_lstm.pt")
    elif (bad := bad + 1) >= PATIENCE_HYB:
        print("Hybrid: ранняя остановка"); break

hyb_train_time = time.time() - t0
hyb_model.load_state_dict(torch.load("artifacts/best_hybrid_lstm.pt", map_location=DEVICE))
print(f"{HYB_LABEL}: лучший val Macro-F1 = {best_hyb_f1:.4f} (эпоха {best_ep}), {hyb_train_time:.1f} сек")
plot_history(hyb_hist, HYB_LABEL.replace("Hybrid: ", ""), "stage9c_hybrid_curves",
             {cfg["ref_name"]: cfg["ref_f1"], "TF-IDF+SVM val": svm["f1"]})

# --- 5. Финальная оценка на test (один раз) и добавление в общую таблицу
t0 = time.time()
P_val_hyb = hyb_probs(hyb_model, va_dl)   # нужны для stacking в Этапе 9d
P_te_hyb = hyb_probs(hyb_model, te_dl)
hyb_inf_time = time.time() - t0
hyb_pred = P_te_hyb.argmax(1)
te_pred[HYB_LABEL], te_prob[HYB_LABEL] = hyb_pred, P_te_hyb
final_table = pd.concat([final_table, pd.DataFrame([{
    "Модель": HYB_LABEL, "Выборка": f"test ({len(test_df)})", "Val Macro-F1": best_hyb_f1,
    **compute_metrics(y_test, hyb_pred), "Train (сек)": hyb_train_time, "Inference (сек)": hyb_inf_time}]).round(4)],
    ignore_index=True)
display(final_table)
print(classification_report(y_test, hyb_pred, target_names=[f"{i}*" for i in range(1, 6)], digits=4))

# Освобождаем GPU и возвращаем модели Этапа 9 (они нужны в Модуле устойчивости)
del opt, hyb_model
free_gpu()
xlmr_model.to(DEVICE); kaz_model.to(DEVICE)


# %% [markdown]
# ### Этап 9d. Stacking-ансамбль (мета-модель поверх всех моделей)
#
# Признаки мета-модели: вероятности XLM-R, kaz-roberta, BiGRU, гибрида, решающие функции LinearSVC,
# язык отзыва (one-hot) и log(длины). Мета-модель — `LogisticRegression(class_weight="balanced")`,
# обучается **только на val**; честная оценка на val — 5-fold `cross_val_predict`.
# `test` используется один раз в конце.

# %%
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

val_texts = val_df.text_clean.tolist()
LANGS = ["kk", "mixed", "ru", "other"]


def svm_scores(texts):
    m = best_linear["TF-IDF + LinearSVC"]
    return m["clf"].decision_function(m["vec"].transform(prep_texts(texts, best_prep_col)))


def meta_features(texts, probs_by_model):
    lang = pd.Series(texts).map(detect_language)
    lang_oh = np.stack([(lang == l).values.astype(np.float32) for l in LANGS], 1)
    length = np.log1p(pd.Series(texts).str.split().str.len().values)[:, None]
    return np.hstack([*probs_by_model, svm_scores(texts), lang_oh, length])


STACK_BASE = ["XLM-RoBERTa-base", "kaz-roberta-conversational", "BiGRU"]
P_val = [PREDICTORS[n](val_texts) for n in STACK_BASE] + [P_val_hyb]
P_te = [te_prob[n] for n in STACK_BASE] + [P_te_hyb]
X_meta_va, X_meta_te = meta_features(val_texts, P_val), meta_features(test_texts, P_te)
y_va = val_df.label_5.values

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
best_C, best_cv_f1 = None, -1
for C in [0.03, 0.1, 0.3, 1.0, 3.0]:
    meta = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))
    f1 = f1_score(y_va, cross_val_predict(meta, X_meta_va, y_va, cv=cv), average="macro")
    print(f"C={C}: val Macro-F1 (5-fold CV) = {f1:.4f}")
    if f1 > best_cv_f1:
        best_C, best_cv_f1 = C, f1

meta = make_pipeline(StandardScaler(), LogisticRegression(C=best_C, class_weight="balanced", max_iter=2000))
meta.fit(X_meta_va, y_va)
stack_pred = meta.predict(X_meta_te)
te_pred["Stacking (мета-LogReg)"] = stack_pred
final_table = pd.concat([final_table, pd.DataFrame([{
    "Модель": "Stacking (мета-LogReg)", "Выборка": f"test ({len(test_df)})", "Val Macro-F1": best_cv_f1,
    **compute_metrics(y_test, stack_pred), "Train (сек)": np.nan, "Inference (сек)": np.nan}]).round(4)],
    ignore_index=True)
display(final_table.sort_values("Macro-F1", ascending=False))
print(classification_report(y_test, stack_pred, target_names=[f"{i}*" for i in range(1, 6)], digits=4))

# Насколько модели ошибаются по-разному (если согласие ~1.0 — ансамбль бесполезен)
AGREE_MODELS = STACK_BASE + ["TF-IDF + LinearSVC", HYB_LABEL]
agree = pd.DataFrame({a: {b: (te_pred[a] == te_pred[b]).mean() for b in AGREE_MODELS} for a in AGREE_MODELS})
print("Доля совпадающих предсказаний на test:")
display(agree.round(3))
