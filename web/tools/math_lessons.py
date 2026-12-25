"""Build the optional algorithm track and its offline Markdown workbook."""
import inspect
import math
from zipfile import ZipFile, ZipInfo

import chapters
import math_sim

HEADINGS = {
    "principle": "问题与原理",
    "worked": "手算一个例子",
    "experiment": "控制变量实验",
    "codeSection": "用 Python 复算",
    "boundary": "适用边界与延伸阅读",
}


def lesson(item, experiment, source, index):
    lab = item["lab"]
    axis, metric, rows = (experiment[key] for key in ("axis", "metric", "samples"))
    xs, ys = zip(*rows)
    setup = lab["setup"]

    def ask(step, question, options, why, summary, detail, offset):
        # The author supplies the right choice first. Rotate it across lessons.
        answer = (index + offset) % len(options)
        options.insert(answer, options.pop(0))
        return dict(q=question, options=options, answer=answer, why=why, summary=summary,
                    detail=detail, step=step, section=HEADINGS[chapters.ALGORITHM_KEYS[step]])

    def compute(i, offset, step):
        return ask(step, f"当「{axis}」为 {xs[i]} 时，「{metric}」约为多少？",
                   [ys[i], ys[i-1], ys[i+1]], f"{setup} 代入 {xs[i]} 得 {ys[i]}。",
                   f"估算{metric}", setup, offset)

    guess = lab["prediction"]
    rising = float(ys[5]) > float(ys[0])
    think = [
        ask(0, guess["q"], [guess["yes"], guess["no"]], item["rule"] + item["example"],
            "先判断计算关系", item["question"], 0),
        ask(2, f"「{axis}」从 {xs[0]} 改为 {xs[5]}，「{metric}」会怎样变化？",
            ["增大", "减小", "保持不变"] if rising else ["减小", "增大", "保持不变"],
            f"{setup} 两端的结果分别为 {ys[0]} 和 {ys[5]}。", "预测变化方向", setup, 1),
        compute(1, 2, 2),
    ]
    answer = ["成立", "不成立"]
    if not lab["correct"]:
        answer.reverse()
    quiz = [
        ask(1, f"沿用实验设置，若观察到「{metric}」约为 {ys[4]}，下列哪一个「{axis}」能得到这个结果？",
            [xs[4], xs[2], xs[5]], f"{setup} 逐个代入，{xs[4]} 对应 {ys[4]}。",
            "根据输出反推输入", setup, 0),
        compute(3, 1, 2),
        ask(4, "这个判断成立吗？“" + lab["claim"] + "”", answer, lab["why"],
            "检查成立条件", "找出判断依赖的前提，再尝试构造一个反例。", 1 - index // 3 % 2),
        ask(3, f"按本章程序，依次输入 {xs[0]} 与 {xs[2]}，哪一行是「{metric}」的输出顺序？",
            [f"{ys[a]} → {ys[b]}" for a, b in ((0, 2), (2, 0), (0, 5))],
            f"{setup} 分别得到 {ys[0]} 与 {ys[2]}。", "复查两次计算", setup, 2),
    ]
    return dict(think=think, quiz=quiz[:3], extraQuiz=quiz[3:], quizSteps=[q["step"]+1 for q in quiz],
                reflect=[dict(id="reason", q=item["question"], ref=item["rule"]),
                         dict(id="limit", q=f"怎样验证或反驳“{lab['claim'].rstrip('。')}”？", ref=lab["why"])],
                attribution=source["attribution"],
                open=f"如果要把「{metric}」用于真实任务，除了「{axis}」，你还会改变哪个条件？怎样检验它的影响？",
                summary=dict(brief=item["rule"], detail=item["example"] + lab["why"]))


def build(data):
    assert list(HEADINGS) == chapters.ALGORITHM_KEYS
    items = [item for group in data["math"] for item in group["items"]]
    assert len(items) == len(math_sim.CASES) == len(chapters.ALGORITHMS)
    data["algorithmChapters"] = chapters.ALGORITHMS
    for i, (entry, item) in enumerate(zip(chapters.ALGORITHMS, items)):
        key, view = item["id"], entry["view"]
        assert view == "algo-" + key and key in math_sim.CASES and view not in data
        item["view"] = view
        axis, metric, inputs, fn = math_sim.CASES[key]
        rows = list(math_sim.samples(key))
        assert len(rows) == len(set(inputs)) == len(set(y for x, y in rows)) == 6, key
        assert all(math.isfinite(float(y)) for x, y in rows), key
        lab = item["lab"]
        assert isinstance(lab["correct"], bool) and all(lab[f].strip() for f in ("setup", "claim", "why"))
        experiment = dict(axis=axis, metric=metric, samples=rows, text=lab["setup"])
        code = "import math\n\n" + inspect.getsource(fn).split("\n", 1)[1]
        code += f"\nfor x in {inputs}:\n    print(x, format(round({fn.__name__}(x), 8) or 0, '.7g'))"
        sections = {k: {"title": v} for k, v in HEADINGS.items()}
        sections["principle"].update(text=item["rule"], question=item["question"])
        sections["worked"]["text"] = item["example"]
        sections["experiment"].update(experiment)
        sections["boundary"].update(text=lab["why"], claim=lab["claim"], correct=lab["correct"])
        sections["codeSection"].update(file="example/math_sim.py", run=f"python3 example/math_sim.py {key}",
                                       notes=["下方为本章可单独运行的代码。结果先保留八位小数，再显示至多七位有效数字。"])
        data[view] = dict(view=view, title=item["title"], sections=sections, item=key, related=item["section"],
                          paper=item.get("paper"), simCode=dict(file="example/math_sim.py", lines=code.splitlines()),
                          simOutput="\n".join(f"{x} → {y}" for x, y in rows))
        linked = data["lessons"][item["section"].split(":")[0]]
        data["lessons"][view] = lesson(item, experiment, linked, i)
        del item["lab"]  # keep questions outside the searchable reference


def markdown(data, entry):
    view = entry["view"]
    d, content = data[view], data["lessons"][view]
    parts = ["# " + entry["title"], entry["group"] + " · " + entry["goal"]]
    answers = []

    def questions(qs):
        for i, q in enumerate(qs, 1):
            choices = "　".join(f"{chr(65+j)}. {v}" for j, v in enumerate(q["options"]))
            parts.extend([f"**{i}. {q['q']}**", choices, f"> {q['summary']}　{q['detail']}"])
            answers.append(f"**{i}. {chr(65+q['answer'])}**　{q['why']}")

    parts.append("## 猜猜看")
    answers.append("### 预测题")
    questions(content["think"])
    parts.append("## 探索阅读")
    for key, sec in d["sections"].items():
        parts.append("### " + sec["title"])
        if key == "boundary":
            parts.append("判断一下，“" + sec["claim"] + "”")
        if sec.get("text"):
            parts.append(sec["text"])
        if key == "experiment":
            parts.append(f"| {sec['axis']} | {sec['metric']} |\n| --- | --- |\n" +
                         "\n".join(f"| {x} | {y} |" for x, y in sec["samples"]))
        if key == "codeSection":
            parts.append("```python\n" + "\n".join(d["simCode"]["lines"]) + "\n```")
    if d["paper"]:
        parts.append("[原论文](https://arxiv.org/abs/" + d["paper"] + ")")
    parts.append("## 我问你答")
    parts.extend("- " + r["q"] for r in content["reflect"])
    parts.append("### 应用归因")
    parts.append("结合关联章节，判断各项主要由 LLM、GPU 还是引擎负责。")
    answers.append("### 应用归因")
    for card in content["attribution"]:
        label = card.get("label") or card["title"]
        parts.append("- " + label)
        owner = {"model": "LLM", "gpu": "GPU", "engine": "引擎"}[card["bucket"]]
        answers.append(f"- {label} → {owner}。{card['why']}")
    parts.append("### 章节测验")
    answers.append("### 章节测验")
    questions(content["quiz"] + content["extraQuiz"])
    parts.extend(["### 开放思考", content["open"], "## 答案与解析", *answers,
                  "## 参考总结", content["summary"]["brief"], content["summary"]["detail"]])
    return "\n\n".join(parts) + "\n"


def workbook(data, path):
    # Fixed metadata and uncompressed UTF-8 keep CI output byte-identical across platforms.
    with ZipFile(path, "w") as archive:
        index = ["# 大模型中的数学与算法", "每章包含预测、原理、算例、可独立运行的 Python 代码、测验与解析。"]
        last = None
        for i, entry in enumerate(data["algorithmChapters"], 1):
            if last != entry["group"]:
                last = entry["group"]
                index.append("\n## " + last + "\n")
            filename = f"{i:03d}-{entry['view'][5:]}.md"
            archive.writestr(ZipInfo(filename), markdown(data, entry))
            index.append(f"- [{entry['title']}]({filename})")
        archive.writestr(ZipInfo("README.md"), "\n".join(index) + "\n")
