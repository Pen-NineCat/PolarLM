import unittest
from xml.etree import ElementTree

from polarenc.source_domain_internal_figure import paint


class TestPE8XInternalFigure(unittest.TestCase):
    def test_complete_internal_counts_make_two_different_domains_explicit(self):
        x = [list(range(3200, 3500, 50)) for _ in range(10)]
        data = {d:{'MB':x,'SB':x} for d in ('sst2','amazon')}
        svg = paint(data)
        doc=ElementTree.fromstring(svg)
        self.assertEqual(len(doc.findall('.//{*}polyline')),4)
        self.assertIn('not a shared test panel',svg)
        data['sst2']['MB'] = x[:-1]
        with self.assertRaisesRegex(ValueError, 'complete'):
            paint(data)
