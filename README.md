# 你好，我是 P-Liseon 👋

我喜欢顺着一个具体问题学技术。读 Kafka 时，我会跟着一条消息从发送走到消费；读 Transformer 时，我会跟着一个 token 从输入走到注意力计算。这里整理了我的学习方向和可以直接翻看的代码。

## 最近在学 Kafka

我在用 Java 文档处理任务理解 Kafka 4.x 和 KRaft：用户上传文件后，后台怎样接手任务？如果生产者没收到回包，重试时 Broker 怎么认出已经写过的那一批？

最近关注的是消费进度。比如一个消费组的 lag 已经降到 0，后台可能还有文档没处理完。排查时，我会把分区末端、已提交位点和实际完成的任务数放在一起看。[Apache Kafka 文档](https://kafka.apache.org/43/)

## 可以从这些代码开始

| 内容 | 可以看什么 |
| --- | --- |
| Transformer 学习笔记 · Python / PyTorch | 从词嵌入、位置编码读到注意力掩码，对照每一步的张量维度。[分步实现](https://github.com/P-Liseon/P-Liseon/blob/master/Transformer难点实现.py) · [Jupyter 笔记](https://github.com/P-Liseon/P-Liseon/blob/master/demo.ipynb) |
| 张量操作小练习 · PyTorch | 遇到 `transpose`、`unsqueeze` 或 `softmax` 时，可以单独看对应的小例子，再回到模型代码。[练习目录](https://github.com/P-Liseon/P-Liseon/tree/master/Know_better) |
| 文档服务命令行客户端 · C++ / Oat++ | 从 `docList`、`docApply` 和 `docDownload` 三个命令，看文档列表、访问申请和下载怎样调用服务端 API。[客户端实现](https://github.com/P-Liseon/hw-2021Fall-client/blob/master/src/CLIClient.cpp) |

### Transformer 学习参考

做这些笔记时，我参考了 B 站的 deepthoughts 和「数学家是我理想」。后者的博客也适合和代码对照着读。[B 站 Transformer 代码讲解检索](https://search.bilibili.com/all?keyword=transformer%E4%BB%A3%E7%A0%81) · [数学家是我理想的视频](https://www.bilibili.com/video/BV1mk4y1q7eK/) · [配套博客](https://wmathor.com/index.php/archives/1438/)
