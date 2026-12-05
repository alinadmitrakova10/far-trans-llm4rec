import unittest

from run_encoder import candidate_recall


class CandidateRecallTest(unittest.TestCase):
    def test_counts_pairs_and_separates_repeat_from_sell_only_new(self):
        pools = {'u1': ['A', 'B'], 'u2': ['A'], 'u3': ['C']}
        history = {'u1': {'A': 2}, 'u2': {'B': 1}, 'u3': {'C': 1}}
        truth = {'u1': {'A', 'B'}, 'u2': {'A', 'B'}}
        self.assertEqual(candidate_recall(pools, history, truth), {
            'all': {'hits': 3, 'total': 4, 'recall': .75},
            'repeat': {'hits': 1, 'total': 2, 'recall': .5},
            'new': {'hits': 2, 'total': 2, 'recall': 1.0},
        })
