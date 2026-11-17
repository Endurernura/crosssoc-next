import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from exp import protocol as P
from exp.performance import data as D
from exp.performance.data import fold_indices, metrics, _read_split_file
from exp.performance.train import parser


class ProtocolTests(unittest.TestCase):
    def test_main_budget(self):
        a = parser().parse_args(['--scenario', 'l09_random5', '--fold', '0'])
        self.assertEqual(a.epochs, P.EPOCHS)
        self.assertEqual(a.variant, 'full')
        self.assertEqual(P.EPOCHS, 50)
        self.assertEqual(P.PATIENCE, 20)

    def test_transfer_stop_is_source_train_only(self):
        s = dict(ids=np.arange(100), kind='transfer', folds={'fold_val_0': np.arange(20)})
        tr, st, ev = fold_indices(s, 0)
        self.assertFalse(set(tr) & set(st))
        self.assertFalse(set(tr) & set(ev))
        self.assertFalse(set(st) & set(ev))
        self.assertEqual(len(tr) + len(st) + len(ev), 100)
        self.assertTrue(np.array_equal(st, fold_indices(s, 0)[1]))

    def test_within_selection_preserved(self):
        s = dict(ids=np.arange(100), kind='within', folds={'fold_val_0': np.arange(20)})
        tr, st, ev = fold_indices(s, 0)
        self.assertTrue(np.array_equal(st, ev))

    def test_bias_definition(self):
        v = metrics([1, 2, 3], [2, 3, 4])
        self.assertEqual(v['bias'], 1)
        self.assertEqual(v['rmse'], 1)


class SplitAssetTests(unittest.TestCase):
    """The packaged index-only splits must partition every dataset exactly once."""

    def test_packaged_splits_partition_their_dataset(self):
        contract = D.identity_contract()
        for dataset, entry in contract.items():
            for name, spec in entry['splits'].items():
                path = D.SPLIT_DIR / f"{dataset}__{name}"
                self.assertTrue(path.exists(), path)
                n = entry['rows']
                folds = _read_split_file(path, n)
                sizes = {k: int(v.size) for k, v in folds['folds'].items()}
                self.assertEqual(sizes, spec['fold_sizes'], (dataset, name))
                self.assertIsNone(folds['point_ids'])   # index-only asset

    def test_every_scenario_resolves_to_a_split_asset(self):
        for name, (dataset, split_name, *_rest) in D.SCENARIOS.items():
            path = D.SPLIT_DIR / f"{dataset}__{split_name}"
            self.assertTrue(path.exists(), (name, path))

    def test_non_partition_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'bad.npz'
            np.savez_compressed(path, fold_val_0=np.array([0, 1, 2]),
                                fold_val_1=np.array([3, 4]))
            with self.assertRaises(ValueError):
                _read_split_file(path, 6)          # one row is missing
            np.savez_compressed(path, fold_val_0=np.array([0, 1, 2]),
                                fold_val_1=np.array([3, 4, 5, 6]))
            with self.assertRaises(ValueError):
                _read_split_file(path, 6)          # out of range / wrong total

    def test_point_id_guard_rejects_foreign_ordering(self):
        entry = D.identity_contract()['LUCAS2009']
        ids = np.arange(entry['rows'], dtype=np.int64)
        with self.assertRaises(ValueError):
            # The packaged folds index the frozen POINT_ID order, not a dummy array.
            D.load_splits(D.SPLIT_DIR, 'LUCAS2009', 'random5.npz', ids)

    def test_manifest_row_counts(self):
        contract = D.identity_contract()
        expected = {'LUCAS2009': 17916, 'LUCAS2015': 21782, 'LUCAS2009_2015_revisit': 14681}
        for dataset, rows in expected.items():
            self.assertEqual(contract[dataset]['rows'], rows)
            self.assertEqual(len(contract[dataset]['point_ids_sha256']), 64)


if __name__ == "__main__":
    unittest.main()
