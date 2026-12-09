"""KYS – Keep Yourself Safe. Trains the SMS scam classifier, evaluates it, and builds the web app.
Run:  python train_eval.py   (needs sms.tsv, template.html, scikit-learn, numpy; node optional for the parity check)"""
import re, json, time, subprocess, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

def prep(t):
    t = t.lower()
    t = re.sub(r"https?://\S+|www\.\S+", " urltoken ", t)
    return re.sub(r"\d{5,}", " longnum ", t)

import csv, glob, os
def load():
    """Uses a Kaggle CSV from ./kaggle/ if present (any column names; labels ham/spam or 0/1), else the GitHub copy sms.tsv."""
    f = next(iter(glob.glob("kaggle/spam*.csv")), None)
    if f:
        MAP = {"ham": "ham", "spam": "spam", "0": "ham", "1": "spam"}
        R = list(csv.reader(open(f, encoding="latin-1", newline="")))[1:]
        nc = max(len(r) for r in R)
        lab = max(range(nc), key=lambda c: sum(len(r) > c and r[c].strip().lower() in MAP for r in R))
        txt = max((c for c in range(nc) if c != lab), key=lambda c: np.mean([len(r[c]) if len(r) > c else 0 for r in R]))
        return [[MAP[r[lab].strip().lower()], r[txt]] for r in R if len(r) > max(lab, txt) and r[lab].strip().lower() in MAP], "Kaggle file " + os.path.basename(f)
    return [l.rstrip("\n").split("\t", 1) for l in open("sms.tsv", encoding="utf-8", errors="ignore") if "\t" in l], "public GitHub copy (justmarkham/pycon-2016-tutorial, sms.tsv), NOT downloaded from Kaggle"
rows, SRC = load()
y = np.array([r[0] == "spam" for r in rows], dtype=int); X = [r[1] for r in rows]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
vec = TfidfVectorizer(preprocessor=prep, max_features=1500, min_df=2)
clf = LogisticRegression(C=10, class_weight="balanced", max_iter=2000).fit(vec.fit_transform(Xtr), ytr)
lr = lambda texts: clf.predict_proba(vec.transform(texts))[:, 1]

KW = re.compile(r"free|win\b|won\b|prize|claim|urgent|cash|txt|call now|congratulations|[£$]")
URL = re.compile(r"https?://|www\.|\b\d{5,}\b")
kw = lambda t: int(bool(URL.search(t.lower()) or KW.search(t.lower())))

def metrics(yt, yp):
    p, r, f, _ = precision_recall_fscore_support(yt, yp, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    return dict(acc=round(accuracy_score(yt, yp), 4), prec=round(p, 4), rec=round(r, 4), f1=round(f, 4), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

pte = lr(Xte)
res = {"Majority class (always ham)": metrics(yte, np.zeros_like(yte)),
       "Keyword + link rules (baseline)": metrics(yte, [kw(t) for t in Xte]),
       "TF-IDF + Logistic Regression (KYS)": metrics(yte, (pte >= .5).astype(int))}

CH = [("Congratulations! You have won a $1000 gift card. Click http://bit.ly/claim-now to claim your prize.", 1),
("Your account has been suspended. Verify your identity at http://secure-bank-login.xyz within 24 hours.", 1),
("Your parcel is held at customs. Pay a 15 baht fee at http://dhl-redelivery.top to release it.", 1),
("Earn 5000 per day working from home! Message me on LINE to start now.", 1),
("Dear customer, you are owed a tax refund of 312.40. Submit your details at hmrc-refund.co", 1),
("Your Netflix payment failed. Update your billing details at netflix-billing-update.com", 1),
("Hi Mum, I lost my phone, this is my new number. Can you transfer some money to this account for me please?", 1),
("Hey, are we still meeting at 7 for dinner?", 0),
("Your OTP is 482913. Do not share it with anyone.", 0),
("Your card ending 1234 was used for 450 THB at 7-Eleven. If this was not you, call the number on your card.", 0),
("Call me when you get this, it is urgent, grandma is in hospital", 0),
("Reminder: your dentist appointment is tomorrow at 10am. Reply Y to confirm.", 0)]
ct = [c[0] for c in CH]; pc = lr(ct)
ch = [dict(t=t, y=l, p=round(float(p), 3), lr=int(p >= .5), kw=kw(t)) for (t, l), p in zip(CH, pc)]
res_ch = dict(n=len(ch), lr_correct=sum(c["lr"] == c["y"] for c in ch), kw_correct=sum(c["kw"] == c["y"] for c in ch))

t0 = time.perf_counter()
for _ in range(300): lr([Xte[0]])
lat = round((time.perf_counter() - t0) / 300 * 1000, 2)

terms = sorted(vec.vocabulary_, key=vec.vocabulary_.get)
model = dict(t=terms, i=[round(float(v), 4) for v in vec.idf_], w=[round(float(v), 4) for v in clf.coef_[0]], b=round(float(clf.intercept_[0]), 4))
import pandas as pd
call = cmodel = None
AR = "kaggle/internet_scams_archive.csv"
if os.path.exists(AR):
    D = pd.read_csv(AR, low_memory=False); D["message_text"] = D["message_text"].fillna("")
    SM = D[(D["platform"] == "SMS") & (D["language"] == "English")]; CL = D["platform"].isin(["Phone Call", "Voice Call (Transcript)"])
    call = dict(n_xs=len(SM), n_scam=int((SM["label"] == "Scam").sum()), xs=metrics((SM["label"] == "Scam").astype(int), (lr(list(SM["message_text"])) >= .5).astype(int)), n_call_rows=int(CL.sum()), n_call_benign=int((CL & (D["label"] == "Benign")).sum()))
M = dict(n_total=len(X), n_train=len(Xtr), n_test=len(Xte), n_spam=int(y.sum()), res=res, ch=ch, res_ch=res_ch, lat=lat, feats=len(terms), parity=None, call=call)
tpl = open("template.html", encoding="utf-8").read()
core = re.search(r"//CORE-START(.*?)//CORE-END", tpl, re.S).group(1)
try:
    json.dump(Xte[:300], open("/tmp/t.json", "w"))
    open("/tmp/p.js", "w").write("const MODEL=" + json.dumps(model) + ";" + core + "console.log(JSON.stringify(require('/tmp/t.json').map(t=>ml(t).p)))")
    jp = json.loads(subprocess.run(["node", "/tmp/p.js"], capture_output=True, text=True, check=True).stdout)
    M["parity"] = float(np.max(np.abs(np.array(jp) - lr(Xte[:300]))))
except Exception as e: print("parity check skipped:", e)
open("kys_scam_checker.html", "w", encoding="utf-8").write(tpl.replace("__MODEL__", json.dumps(model)).replace("__METRICS__", json.dumps(M)).replace("__CALLMODEL__", json.dumps(cmodel)))
json.dump(M, open("metrics.json", "w"), indent=1)

k = res["TF-IDF + Logistic Regression (KYS)"]
md = [f"# KYS results (actual run)\n\nData: SMS Spam Collection ({M['n_total']} messages, {M['n_spam']} spam). Stratified 80/20 split, seed 42: {M['n_train']} train / {M['n_test']} test. Features: {M['feats']} TF-IDF unigrams.\n",
      "| Model | Accuracy | Precision | Recall | F1 | FP | FN |\n|---|---|---|---|---|---|---|"]
md += [f"| {n} | {m['acc']:.3f} | {m['prec']:.3f} | {m['rec']:.3f} | {m['f1']:.3f} | {m['fp']} | {m['fn']} |" for n, m in res.items()]
md += [f"\nSingle-message latency (Python): {lat} ms. Browser/Python probability parity (max abs diff, 300 msgs): {M['parity']}.\n",
       f"## Hand-written challenge set ({len(ch)} cases): KYS {res_ch['lr_correct']}/{len(ch)}, keyword baseline {res_ch['kw_correct']}/{len(ch)}\n", "| Message | Truth | KYS score | KYS | Baseline |\n|---|---|---|---|---|"]
md += [f"| {c['t']} | {'scam' if c['y'] else 'legit'} | {c['p']} | {'scam' if c['lr'] else 'legit'}{'' if c['lr']==c['y'] else ' ✗'} | {'scam' if c['kw'] else 'legit'}{'' if c['kw']==c['y'] else ' ✗'} |" for c in ch]
if call: md += [f"\n## Domain-shift check (synthetic data)\nKaggle internet_scams_archive.csv is fully synthetic (template-generated). The SMS model (trained on real spam.csv) on its {call['n_xs']} English SMS rows ({call['n_scam']} scams): accuracy {call['xs']['acc']:.3f}, precision {call['xs']['prec']:.3f}, recall {call['xs']['rec']:.3f}, F1 {call['xs']['f1']:.3f}.\n\nThe archive has {call['n_call_rows']} phone-call rows and {call['n_call_benign']} of them are benign, so it cannot be used to train or test a scam-vs-normal call classifier."]
md += ["\n## Declarations\n- Dataset: SMS Spam Collection. Source: " + SRC + "\n- Extra data: Kaggle internet_scams_archive.csv (24,000 rows, ALL synthetic/template-generated), used only for a domain-shift test. It is NOT the call-transcripts dataset named in the proposal, and its call rows are all scams, so call mode is NOT trained or evaluated on it.\n- Libraries: scikit-learn, numpy, pandas. No pretrained models.\n- AI assistance: the code and page were written with Claude (Anthropic); the group ran and must understand it.\n- Call mode is rule-based and has NOT been evaluated on real calls.\n- The challenge cases are hand-written by us, not a benchmark."]
open("results.md", "w", encoding="utf-8").write("\n".join(md))
print(json.dumps(res, indent=0)); print(res_ch, lat, M["parity"]); [print(c["lr"] == c["y"], c["p"], c["t"][:60]) for c in ch]
