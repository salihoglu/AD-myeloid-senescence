"""Software fixtures only; these arrays are never used as study data."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from geroscience.frozen_transfer import save_model, load_model


class FrozenTransferTests(unittest.TestCase):
    def test_roundtrip_and_tampering(self):
        x = np.array([[0., 2.], [1., 1.], [2., 0.], [3., 1.]])
        scaler = StandardScaler().fit(x)
        clf = LogisticRegression(random_state=0).fit(scaler.transform(x), [0, 0, 1, 1])
        audit = {'training_donor_ids': ['fixture_train'], 'heldout_donor_ids': ['fixture_test']}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model.json'
            save_model(path, scaler, clf, .7, ['fixture_a', 'fixture_b'], audit)
            loaded_scaler, loaded_clf, threshold, genes, _ = load_model(path)
            np.testing.assert_allclose(loaded_clf.predict_proba(loaded_scaler.transform(x)),
                                       clf.predict_proba(scaler.transform(x)), rtol=1e-14, atol=1e-14)
            self.assertEqual(threshold, .7)
            self.assertEqual(genes, ['fixture_a', 'fixture_b'])
            with self.assertRaises(ValueError):
                loaded_scaler.transform(np.zeros((2, 3)))
            content = json.loads(path.read_text())
            content['payload']['threshold'] = .2
            path.write_text(json.dumps(content))
            with self.assertRaises(ValueError):
                load_model(path)

    def test_donor_overlap_rejected(self):
        x = np.array([[0.], [1.], [2.], [3.]])
        scaler = StandardScaler().fit(x)
        clf = LogisticRegression().fit(scaler.transform(x), [0, 0, 1, 1])
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                save_model(Path(folder) / 'bad.json', scaler, clf, .5, ['fixture'],
                           {'training_donor_ids': ['same'], 'heldout_donor_ids': ['same']})
