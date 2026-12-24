import base64
import io
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.config import ALL_FEATURES, MODEL_PATH, TEXT_MODEL_PATH
from src.data import build_preprocessor, map_credit_card, map_ecommerce, map_insurance, split_domain
from src.model import AdaGradMLP, AdaGradSoftmax
from src.text_train import load_email_csv, load_sms_csv, make_svd, make_vectorizer
from src.train import pick_threshold


def test_mappers_produce_unified_schema() -> None:
    cc_raw = pd.DataFrame(
        {"Time": [10.0, 20.0], "Amount": [50.0, 120.0], "Class": [0, 1], **{f"V{i}": [0.1, -0.2] for i in range(1, 29)}}
    )
    ec_raw = pd.DataFrame(
        {
            "signup_time": ["2025-01-01 00:00:00", "2025-01-01 01:00:00"],
            "purchase_time": ["2025-01-01 00:10:00", "2025-01-01 01:00:05"],
            "purchase_value": [40.0, 90.0],
            "age": [25, 34],
            "source": ["SEO", "Ads"],
            "browser": ["Chrome", "Safari"],
            "class": [0, 1],
        }
    )
    ins_raw = pd.DataFrame(
        {
            "Fault": ["Policy Holder", "Third Party"],
            "BasePolicy": ["Liability", "Collision"],
            "Deductible": [400, 500],
            "Year": [1995, 1996],
            "Age": [30, 45],
            "FraudFound_P": [1, 0],
        }
    )
    cc_X, _ = map_credit_card(cc_raw)
    ec_X, _ = map_ecommerce(ec_raw)
    ins_X, _ = map_insurance(ins_raw)
    assert list(cc_X.columns) == ALL_FEATURES
    assert [c for c in ec_X.columns if c != "_order"] == ALL_FEATURES
    assert list(ins_X.columns) == ALL_FEATURES


def test_chronological_split_for_ecommerce() -> None:
    n = 100
    ec_raw = pd.DataFrame(
        {
            "signup_time": pd.date_range("2025-01-01", periods=n, freq="h"),
            "purchase_time": pd.date_range("2025-01-01 00:30:00", periods=n, freq="h"),
            "purchase_value": np.linspace(10, 100, n),
            "age": np.full(n, 30),
            "source": ["SEO"] * n,
            "browser": ["Chrome"] * n,
            "class": [1 if i % 10 == 0 else 0 for i in range(n)],
        }
    )
    X, y = map_ecommerce(ec_raw)
    X_tr, X_te, y_tr, y_te = split_domain(X, y)
    assert "_order" not in X_tr.columns
    assert len(X_tr) == 80
    assert len(X_te) == 20
    assert len(y_tr) == 80 and len(y_te) == 20


def test_preprocessor_handles_missing_and_unseen() -> None:
    df = pd.DataFrame(
        {
            "domain": ["credit_card", "ecommerce", "insurance"],
            "cat_1": ["card", None, "Policy Holder"],
            "cat_2": ["card", "Chrome", "Liability"],
            "amount": [1.0, np.nan, 6.0],
            "time_sec": [2.0, 3.0, np.nan],
            "age": [0.0, 29.0, 40.0],
            **{f"V{i}": [0.1, 0.0, 0.0] for i in range(1, 29)},
        }
    )
    unseen = df.iloc[[1]].copy()
    unseen["cat_2"] = "NewBrowser"
    prep = build_preprocessor()
    Xt_tr = prep.fit_transform(df)
    Xt_te = prep.transform(unseen)
    assert not np.isnan(Xt_tr).any()
    assert not np.isnan(Xt_te).any()


def test_pick_threshold_bounds() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.05, 0.1, 0.2, 0.6, 0.8, 0.95])
    assert 0.2 <= pick_threshold(y, p) <= 0.6


def test_adagrad_mlp_and_softmax() -> None:
    rng = np.random.default_rng(42)
    X = np.vstack([rng.normal(-1.5, 0.6, (150, 4)), rng.normal(1.5, 0.6, (50, 4))])
    y = np.array([0] * 150 + [1] * 50)
    mlp = AdaGradMLP(hidden=16, lr=0.08, epochs=25, batch_size=64, random_state=42).fit(X, y)
    probs = mlp.predict_proba(X)[:, 1]
    assert mlp.loss_history[-1] < mlp.loss_history[0]
    assert probs[y == 1].mean() > 0.85 and probs[y == 0].mean() < 0.15

    X_multi = np.vstack([rng.normal(-2, 0.5, (60, 4)), rng.normal(0, 0.5, (60, 4)), rng.normal(2, 0.5, (60, 4))])
    y_multi = np.array([0] * 60 + [1] * 60 + [2] * 60)
    sm = AdaGradSoftmax(lr=0.25, epochs=30, batch_size=64, random_state=42).fit(X_multi, y_multi)
    sm_probs = sm.predict_proba(X_multi)
    assert np.allclose(sm_probs.sum(axis=1), 1.0)
    assert (np.argmax(sm_probs, axis=1) == y_multi).mean() > 0.9


def test_text_svd_and_projected_attribution(tmp_path: Path) -> None:
    sms_path = tmp_path / "spam.csv"
    pd.DataFrame(
        {
            "v1": ["spam", "ham", "spam", "ham"],
            "v2": ["URGENT claim free prize now", "See you at lunch tomorrow", "Verify bank password immediately", "Thanks for sending the notes"],
        }
    ).to_csv(sms_path, index=False, encoding="latin-1")
    email_path = tmp_path / "Phishing_Email.csv"
    pd.DataFrame(
        {
            "Email Text": ["Reset your suspended bank account", "Team standup notes attached"],
            "Email Type": ["Phishing Email", "Safe Email"],
        }
    ).to_csv(email_path, index=False)
    combined = pd.concat([load_sms_csv(sms_path), load_email_csv(email_path)], ignore_index=True)
    vec = make_vectorizer()
    tfidf = vec.fit_transform(combined["text"])
    svd = make_svd(tfidf.shape[1])
    reduced = svd.fit_transform(tfidf)
    mlp = AdaGradMLP(hidden=8, lr=0.15, epochs=25, batch_size=6, random_state=42).fit(reduced, combined["label"].to_numpy())
    reasons = mlp.explain_row(
        reduced[0],
        list(vec.get_feature_names_out()),
        top_k=5,
        raw_input=tfidf.toarray()[0],
        projection=svd.components_,
    )
    assert len(reasons) == 5
    assert any(abs(r["contribution"]) > 0.0 for r in reasons)


@pytest.mark.skipif(not (MODEL_PATH.exists() and TEXT_MODEL_PATH.exists()), reason="Local artifacts not present.")
def test_unified_analyze_endpoint() -> None:
    tabular = joblib.load(MODEL_PATH)
    text_art = joblib.load(TEXT_MODEL_PATH)
    assert {"type_model", "type_classes", "thresholds"}.issubset(tabular.keys())
    assert {"svd", "svd_variance", "type_model", "type_classes"}.issubset(text_art.keys())

    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").json()["status"] == "ok"
        assert client.post("/analyze", json={"input": "   "}).status_code == 422

        msg_resp = client.post("/analyze", json={"input": "URGENT! Claim your free cash prize immediately!"})
        assert msg_resp.status_code == 200
        msg = msg_resp.json()
        assert msg["verdict"] in {"FRAUD", "SAFE"}
        assert 0.0 <= msg["confidence"] <= 1.0
        assert "TruncatedSVD" in msg["dim_reduction"]
        assert abs(sum(msg["type_breakdown"].values()) - 1.0) < 0.01

        record = {
            "cat_1": "card",
            "cat_2": "card",
            "amount": 0.0,
            "time_sec": 8.3,
            "age": 0.0,
            **{f"V{i}": -1.0 if i in {4, 10, 12, 14} else 0.0 for i in range(1, 29)},
        }
        record["V14"] = -10.0
        rec_resp = client.post("/analyze", json={"input": record})
        assert rec_resp.status_code == 200
        rec = rec_resp.json()
        assert rec["closest_type"] == "credit_card_fraud"
        assert rec["verdict"] == "FRAUD"
        assert abs(sum(rec["type_breakdown"].values()) - 1.0) < 0.01

        txt_b64 = base64.b64encode(b"URGENT! Verify your bank account immediately!").decode()
        txt_resp = client.post("/analyze/file", json={"filename": "alert.txt", "content_base64": txt_b64})
        assert txt_resp.status_code == 200
        assert txt_resp.json()["mode"] == "single"

        csv_bytes = b"message\nURGENT claim your free prize now\nHey see you at lunch tomorrow\n"
        csv_b64 = base64.b64encode(csv_bytes).decode()
        csv_resp = client.post("/analyze/file", json={"filename": "messages.csv", "content_base64": csv_b64})
        assert csv_resp.status_code == 200
        assert csv_resp.json()["mode"] == "batch"
        assert csv_resp.json()["total"] == 2

        docx_buf = io.BytesIO()
        with zipfile.ZipFile(docx_buf, "w") as zf:
            xml = (
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                "<w:body><w:p><w:r><w:t>Claim your free cash prize now</w:t></w:r></w:p></w:body>"
                "</w:document>"
            )
            zf.writestr("word/document.xml", xml)
        docx_b64 = base64.b64encode(docx_buf.getvalue()).decode()
        docx_resp = client.post("/analyze/file", json={"filename": "note.docx", "content_base64": docx_b64})
        assert docx_resp.status_code == 200
        assert docx_resp.json()["result"]["verdict"] == "FRAUD"

        bad_resp = client.post("/analyze/file", json={"filename": "image.png", "content_base64": txt_b64})
        assert bad_resp.status_code == 422

        assert client.post("/analyze", json={"input": {**record, "amount": "oops"}}).status_code == 422
        assert client.post("/analyze", json={"input": {**record, "V14": "inf"}}).status_code == 422
        null_resp = client.post("/analyze", json={"input": {**record, "amount": None, "cat_1": "unseen_cat"}})
        assert null_resp.status_code == 200
        assert 0.0 <= null_resp.json()["fraud_probability"] <= 1.0

        tab_buf = io.StringIO()
        pd.DataFrame([record]).to_csv(tab_buf, index=False)
        tab_b64 = base64.b64encode(tab_buf.getvalue().encode()).decode()
        tab_resp = client.post("/analyze/file", json={"filename": "card.csv", "content_base64": tab_b64})
        assert tab_resp.status_code == 200
        assert tab_resp.json()["result"]["closest_type"] == "credit_card_fraud"
        assert tab_resp.json()["result"]["verdict"] == "FRAUD"
