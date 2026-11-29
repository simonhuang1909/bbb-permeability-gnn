import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from dataset import load_bbbp_splits

#SMILES molecule to Morgan Fingerprints binary vectors conversion
def featurize_morgan(df, radius=2, fp_size=2048):
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size)
    X, y = [], []
    for smiles, label in zip(df["Drug"], df["Y"]):
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            X.append(mfpgen.GetFingerprintAsNumPy(mol))
            y.append(label)
    return np.array(X), np.array(y)

if __name__ == "__main__":
    train_df, valid_df, test_df = load_bbbp_splits()
    X_train, y_train = featurize_morgan(train_df)
    X_valid, y_valid = featurize_morgan(valid_df)
    X_test, y_test = featurize_morgan(test_df)

    seeds = [42,43,44,45,46]
    valid_aucs, test_aucs = [], []

    for seed in seeds:
        clf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
        clf.fit(X_train, y_train)
        valid_aucs.append(roc_auc_score(y_valid, clf.predict_proba(X_valid)[:,1]))
        test_aucs.append(roc_auc_score(y_test, clf.predict_proba(X_test)[:,1]))
    print(f"Baseline Random Forest | Valid ROC-AUC: {np.mean(valid_aucs):.4f} ± {np.std(valid_aucs):.4f}, Test ROC-AUC: {np.mean(test_aucs):.4f} ± {np.std(test_aucs):.4f}")
