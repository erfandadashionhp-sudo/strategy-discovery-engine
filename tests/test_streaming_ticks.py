import tempfile
import unittest
from pathlib import Path
import pandas as pd
from src.behavioral_engine.streaming import iter_tick_bars


class StreamingTickTests(unittest.TestCase):
    def test_chunk_boundary_preserves_minute_and_tick_direction(self):
        content = ("<DATE> <TIME> <BID> <ASK> <LAST> <VOLUME> <FLAGS>\n"
                   "2024.01.01 00:00:01.000 1.10000 1.10020  \n"
                   "2024.01.01 00:00:30.000 1.10010 1.10030  \n"
                   "2024.01.01 00:01:01.000 1.10020 1.10040  \n"
                   "2024.01.01 00:01:30.000 1.10030 1.10050  \n"
                   "2024.01.01 00:02:01.000 1.10040 1.10060  \n")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"ticks.csv"
            path.write_text(content)
            frames = list(iter_tick_bars(path, chunksize=2, sep=r"\\s+"))
        bars = pd.concat(frames)
        self.assertEqual(list(bars.tick_count), [2,2,1])
        self.assertGreater(bars.iloc[1].tick_imbalance, 0)


if __name__ == "__main__":
    unittest.main()
