# 提交约定

按用户指定文章的 Conventional Commits 结构组织，描述和正文用中文：

```text
<type>(<scope>): <中文变更说明>

需要时用中文解释修改原因、行为影响和验证边界
```

类型：feat 新功能、fix 修复、refactor 重构、test 测试、docs 文档、perf 性能、build 构建、ci 持续集成、chore 杂项。scope 按逻辑模块使用 model、data、train、eval、loss、config、utils、experiment 等，不用文件路径。标题简短（尽量不超过72字符），不加句号；每次提交聚焦一项可解释变更。破坏性变更用 BREAKING CHANGE 标注。

例如：`feat(model): 接入ConCat观测状态与强度积分`。类型和范围保留标准标识，中文用于标题描述及正文。已推送的历史提交不为格式调整而改写。

参考：https://blog.csdn.net/weixin_51524504/article/details/153789068

本地可执行 `git config --local commit.template .gitmessage` 启用模板。
