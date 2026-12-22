"""四个训练样本、一个分歧样本和一次感知机更新。"""

TRAIN = [(120, "蓝", -1), (140, "蓝", -1), (160, "红", 1), (180, "红", 1)]
FIFTH = (170, "蓝", 1)
RATE = 0.2


def vote(condition):
    return 1 if condition else -1


def features(grams, sticker):
    return vote(grams >= 150), vote(sticker == "红")


def score(weights, inputs):
    return sum(w * x for w, x in zip(weights, inputs))


def update(weights, inputs, label, rate):
    if label * score(weights, inputs) > 0:
        return weights
    return tuple(w + rate * label * x for w, x in zip(weights, inputs))


def main():
    grams, sticker, label = FIFTH
    rules = {f"至少 {t} g": lambda g, c, t=t: vote(g >= t) for t in (130, 150, 170)}
    rules["红贴纸"] = lambda g, c: vote(c == "红")
    for name, rule in rules.items():
        errors = sum(rule(g, c) != y for g, c, y in TRAIN)
        prediction = "大" if rule(grams, sticker) == 1 else "小"
        print(f"{name}：前四个错 {errors} 个，第五个预测为{prediction}")

    weights = (0.4, 0.6)
    inputs = features(grams, sticker)
    print(f"更新前得分 {score(weights, inputs):+.2f}")
    weights = update(weights, inputs, label, RATE)
    print(f"更新后得分 {score(weights, inputs):+.2f}")


if __name__ == "__main__":
    main()
