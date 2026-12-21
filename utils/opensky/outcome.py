"""OpenSky app/controls/outcome.js, adapted for in-memory Pillow frames."""


def scroll_moved(before, after, down):
    if before.size != after.size or min(before.size) < 32:
        return False
    width, height = before.size
    # Bound the comparison cost on 4K displays.
    scale = min(1., 440/height)
    size = max(1, round(width*scale)), round(height*scale)
    a, b = (frame.convert("RGB").resize(size).load() for frame in (before, after))
    width, height = size
    gap = max(2, width//55)
    samples = []

    def distance(x, y, offset=0):
        r, g, blue = a[x, y+offset]
        red, green, cyan = b[x, y]
        return abs(r-red)+abs(g-green)+abs(blue-cyan)

    for y in range(round(.12*height), round(.88*height), max(1, (height+99)//100)):
        for col in range(-4, 5):
            x = width//2+col*gap
            if 0 <= x < width and distance(x, y) > 105:
                samples.append((x, y))
    if len(samples) < 12:
        return False

    def best(direction):
        score = 0
        for shift in range(2, round(.88*height)):
            offset = shift*direction
            total, hits, columns, first, last = 0, 0, set(), height, 0
            for x, y in samples:
                if 0 <= y+offset < height:
                    total += 1
                    if distance(x, y, offset) < 56:
                        hits += 1
                        columns.add(x)
                        first, last = min(first, y), max(last, y)
            if hits >= 12 and len(columns) > 1 and last-first >= height*.08 and hits >= total*.65:
                score = max(score, hits)
        return score

    direction = 1 if down else -1
    forward = best(direction)
    return forward >= len(samples)*.25 and forward > best(-direction)*1.12
