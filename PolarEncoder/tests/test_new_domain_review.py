import unittest
from xml.etree import ElementTree

from polarenc.new_domain_review import DOMAINS, overview_svg, verify_auc


class TestNewDomainReview(unittest.TestCase):
    def test_independent_rank_check_handles_ties_and_unsorted_input(self):
        self.assertEqual(verify_auc([2, 0, 2, 3], [0, 0, 1, 1]), .875)
        self.assertEqual(verify_auc([0, 0, 0], [1, 0, 0]), .5)
        self.assertEqual(verify_auc([5, 4, 3], [0, 0, 1]), 0.)

    def test_archival_plot_is_valid_svg_and_contains_every_arm(self):
        means = dict(MB=.5, SB=.75)
        panel = dict(default_and_auc=dict.fromkeys(('tpr', 'tnr', 'roc_auc'), means),
                     positive_misses={'1.0': {'far_rate': means}})
        svg = ElementTree.fromstring(overview_svg(dict.fromkeys(DOMAINS, panel)))
        self.assertEqual(len(svg.findall('.//{http://www.w3.org/2000/svg}circle')), 34)
