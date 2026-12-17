"""Train + compare classifiers on MNIST.   python scripts/train.py [--fast]"""
import argparse, json, time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from hwrec.data import load_mnist
from hwrec.features import hog_features

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--fast", action="store_true", help="use 20k training images")
    ap.add_argument("--baselines", action="store_true")
    a = ap.parse_args()
    xtr, ytr, xte, yte = load_mnist()
    if a.fast:
        xtr, ytr = xtr[:20000], ytr[:20000]
    res = {"train_size": int(len(xtr)), "test_size": int(len(xte))}

    t = time.time(); ftr, fte = hog_features(xtr), hog_features(xte); res["hog_time_s"] = time.time() - t

    t = time.time(); svm = SVC(C=10, gamma="scale", kernel="rbf").fit(ftr, ytr); tt = time.time() - t
    t = time.time(); pred = svm.predict(fte); ti = time.time() - t
    res["HOG+SVM"] = {"accuracy": accuracy_score(yte, pred), "train_s": tt, "predict_s": ti}
    res["confusion_matrix"] = confusion_matrix(yte, pred).tolist()
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(svm, ROOT / "models" / "hog_svm.joblib", compress=3)
    print("HOG+SVM", res["HOG+SVM"])

    if a.baselines:
        flat_tr, flat_te = xtr.reshape(len(xtr), -1) / 255.0, xte.reshape(len(xte), -1) / 255.0
        for name, clf, tr, te in [
            ("Pixels+kNN(k=3)", KNeighborsClassifier(3, n_jobs=-1), flat_tr, flat_te),
            ("Pixels+MLP(256-128)", MLPClassifier((256, 128), max_iter=20, random_state=0), flat_tr, flat_te),
            ("HOG+kNN(k=3)", KNeighborsClassifier(3, n_jobs=-1), ftr, fte)]:
            t = time.time(); clf.fit(tr, ytr); tt = time.time() - t
            t = time.time(); p = clf.predict(te); ti = time.time() - t
            res[name] = {"accuracy": accuracy_score(yte, p), "train_s": tt, "predict_s": ti}
            print(name, res[name])
    (ROOT / "results" / "classifier_results.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
