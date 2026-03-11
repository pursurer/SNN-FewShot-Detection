# Datasets Layout

本目录用于统一记录 few-shot detection 数据协议和实际数据落点，不直接存放第三方仓的脚本说明。

## Planned Benchmark

- benchmark protocol reference: `third_party/FsDet`
- default dataset: `COCO`
- few-shot split policy: follow the COCO base/novel setting used by `FsDet`

## Suggested Layout

```text
datasets/
├── README.md
├── coco/
│   ├── annotations/
│   ├── train2014/
│   ├── val2014/
│   └── trainval2014/
├── cocosplit/
│   ├── datasplit/
│   └── seed*/
└── links_or_manifests/
```

## FsDet COCO Compatibility Note

`FsDet` 文档层使用原始 COCO 的 `train2014/` 和 `val2014/` 说明，但其运行时 few-shot dataset 注册使用：

- `datasets/coco/trainval2014`
- `datasets/coco/val2014`

以及：

- `datasets/cocosplit/datasplit/trainvalno5k.json`
- `datasets/cocosplit/datasplit/5k.json`

因此云端训练机需要保证：

- `trainval2014/` 存在，或由 `train2014/` 与 `val2014/` 构造成可用视图
- `cocosplit/` few-shot split 文件存在并与 `configs/benchmark/coco_fsod_protocol.yaml` 对齐

## What Goes Here

- dataset location notes for local and cloud machines
- converted few-shot split files
- symbolic link instructions if the cloud machine stores data elsewhere

## What Does Not Go Here

- raw third-party repo docs
- experiment outputs
- checkpoints

## Next Step

将 `FsDet` 的 COCO base/novel protocol 摘到 `configs/benchmark/`，并在这里记录数据目录与标注文件名约定。
