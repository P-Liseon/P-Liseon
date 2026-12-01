# Transformer 学习笔记

我学 Transformer 时，会先弄清两个问题。一批长短不同的句子怎样一起计算，解码器又怎样只看见已经生成的词。下面按我复习这两个问题的顺序整理。

## 1. 跟着一句话看注意力掩码

先看脚本里长度分别为 2 和 4 的两句话。为了装进同一个张量，短句末尾要补两个位置。读到 `masked_fill` 时，可以只盯住短句第一个词对应的那一行，看补齐的位置怎样在 softmax 后得到零权重。再看解码器的下三角掩码，这次遮住的是当前位置之后的词。[分步实现](../Transformer难点实现.py)

## 2. 把注意力放回完整模型

打开 Notebook，找到 `DecoderLayer` 里两次调用多头注意力的地方。第一次的 Q、K、V 都来自解码器输入。第二次的 Q 来自解码器上一子层的输出，K、V 来自编码器输出。顺着这两处读，就能区分「回看已经生成的词」和「回到输入句子找信息」。[Jupyter 学习笔记](../demo.ipynb)

## 3. 卡在张量维度时

如果读不顺 `unsqueeze` 或 `transpose`，可以先拿一个小张量试一次，写下操作前后的形状，再回到注意力代码看哪两个维度在做乘法。[PyTorch 小练习](../Know_better/)

## 学习参考

我学习时参考了 B 站的 deepthoughts 和「数学家是我理想」。[Transformer 代码讲解检索](https://search.bilibili.com/all?keyword=transformer%E4%BB%A3%E7%A0%81) · [数学家是我理想的视频](https://www.bilibili.com/video/BV1mk4y1q7eK/) · [配套博客](https://wmathor.com/index.php/archives/1438/)
