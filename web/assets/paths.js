(function () {
  const { LK } = window;
  const { catalog, chapterLink, guide } = LK.library;
  const paths = [
    ["AI 初学者", "gpu transformer anatomy kv"],
    ["推理引擎开发", "kv prefix paged engine vllm sglang llamacpp opt"],
    ["AI 基础设施", "gpu npu cuda nccl ecn"],
    ["KVCache 系统", "prefix paged lmcache mooncake hicache kveval"],
    ["模型部署", "calc opt engine kveval cost"],
    ["LLM 训练", "transformer anatomy train nccl"],
    ["产品与解决方案", "anatomy gpu kveval cost"],
  ];
  function render(p) {
    const done = key => key === "calc" ? p.views.includes(key) :
      key === "cost" ? !!(p.experiments?.A && p.experiments?.B) : !!p.lessons?.[key]?.summary;
    const link = key => key === "calc" ? '<a href="#calc">显存估算</a>' :
      key === "cost" ? '<button data-tab="实验" class="btn ghost">成本对比</button>' : chapterLink(key);
    const goals = { opt: "量化", engine: "并发", kveval: "吞吐", nccl: "分布式通信" };
    return '<p>章节按「完成本章」计入进度。显存估算以打开计算器为准，成本对比需要保存 A、B 两组实验。前置章节可按需补读。</p>' +
      paths.map(([label, path]) => {
        const keys = path.split(" ");
        const requires = [...new Set(keys.flatMap(k => catalog.get(k)?.requires || []))].filter(k => !keys.includes(k));
        return '<details><summary>' + label + '　' + keys.filter(done).length + ' / ' + keys.length +
          '</summary><p>建议先读　' + (requires.map(link).join('、') || '可直接开始') + '</p><ol>' +
          keys.map(key => '<li>' + link(key) + (goals[key] ? " · " + goals[key] : "") + (done(key) ? ' ✓' : '') +
            '</li>').join("") + '</ol></details>';
      }).join("") + '<h3>知识依赖图</h3><p>点击节点进入章节，箭头由前置章节指向延伸章节。</p>' +
      LK.chapters.entries.map(({ view }) => '<article>' + chapterLink(view) + guide(view) + '</article>').join("");
  }
  LK.paths = { paths, render };
})();
