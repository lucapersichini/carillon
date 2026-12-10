"""How loose a block's upper bound of attention scores is (the box of each dimension's smallest and largest key, as in Quest, and the centre-and-radius ball), against the block's true largest score, on random
vectors of 256 values: independent, and bunched around a common centre in each block. Not the real model."""
import numpy as np

rng = np.random.default_rng(1)
d, block, blocks = 256, 64, 512
for spread, name in ((None, 'independent keys'), (0.3, 'keys bunched in each block (spread 0.3 of the centres)')):
    q = rng.standard_normal(d).astype(np.float32)
    if spread is None:
        keys = rng.standard_normal((blocks, block, d)).astype(np.float32)
    else:
        centres = rng.standard_normal((blocks, 1, d)).astype(np.float32)
        keys = centres + spread * rng.standard_normal((blocks, block, d)).astype(np.float32)
    scores = keys @ q / np.sqrt(d)
    true = scores.max(axis=1)
    lo, hi = keys.min(axis=1), keys.max(axis=1)
    box = np.maximum(q * lo, q * hi).sum(axis=1) / np.sqrt(d)
    centre = keys.mean(axis=1)
    radius = np.linalg.norm(keys - centre[:, None, :], axis=2).max(axis=1)
    ball = (centre @ q + np.linalg.norm(q) * radius) / np.sqrt(d)
    best = true.max()
    # a block can be proven irrelevant when its bound is under the largest score by more than ln(1e-3 / block size)
    margin = np.log(block / 1e-3)
    print('%s:' % name)
    print('  the largest score of a block: median %.1f, of all blocks %.1f; the box bound: median %.1f; the ball bound: median %.1f' % (np.median(true), best, np.median(box), np.median(ball)))
    print('  blocks provably irrelevant (bound %.1f under the best score): truly %.0f%%, by the box %.0f%%, by the ball %.0f%%' % (margin, 100 * np.mean(true < best - margin), 100 * np.mean(box < best - margin), 100 * np.mean(ball < best - margin)))
    # picking blocks by the bound instead: how often the truly best blocks are among the first tenth ranked
    top = set(np.argsort(-true)[:blocks // 50])
    for label, bound in (('box', box), ('ball', ball)):
        first = set(np.argsort(-bound)[:blocks // 10])
        print('  of the %d truly best blocks, %d are among the %d the %s ranks first' % (len(top), len(top & first), blocks // 10, label))
