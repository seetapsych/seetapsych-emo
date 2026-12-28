# SeetaPsych Emo

> SeetaPsych 面部情感识别算法模块，覆盖动作单元、离散表情与效价-唤醒维度情感估计。

简体中文 | [English](README.md)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](pyproject.toml)
[![License](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)

## 使用方式

本项目已纳入 seetapsych-lib 默认配置，直接通过 `seetapsych-manager download` 即可下载使用。

具体用法请参考 [SeetaPsych](https://github.com/seetapsych/seetapsych-lib) 主库文档。

如需额外加载本项目的算法模块，可通过以下方式：

### WebUI

运行 `seetapsych-webui` 时通过 `--files` 参数加载：

```
seetapsych-webui --files seetapsych_emo/modules/emonet.yml
```

### 编程调用

在代码中添加以下内容以加载并使用本算法模块：

```python
from seetapsych_lib.runtime.factory import Factory
from seetapsych_lib.runtime.pipeline import Pipeline

factory = Factory()
factory.load_file_modules("seetapsych_emo/modules/emonet.yml")

pipeline = Pipeline(factory, ...)

pipeline.add_attributes("face/expression", "face/action_units", "face/dimensional_affect")
```

完整的端到端可视化示例：

* [examples/image_emonet.py](examples/image_emonet.py)：在静态图片上展示表情、面部动作单元（AU）和效价-唤醒（VA）估计结果。
* [examples/camera_emonet.py](examples/camera_emonet.py)：通过摄像头异步进行实时表情识别，并显示表情置信度条形图和 VA 面板。
* [examples/video_emonet.py](examples/video_emonet.py)：分析离线视频，在人脸上叠加肌肉激活区域，并显示表情和 AU 得分以及 VA 轨迹。

#### 摄像头

连接摄像头后，运行 `python examples/camera_emonet.py`。绿色方框标出当前面板所对应的人脸。按 `F` 切换全屏，按 `Esc`、`Q` 或 `X` 退出。初始窗口大小会自动适配桌面。调整窗口大小或最大化时，程序会保持摄像头画面的宽高比，并按当前显示区域的分辨率重绘面板。

推理期间，面板会保留上一次的结果，直到新结果返回。未检测到人脸时，面板会清空各项得分；推理出错时，预览窗口会关闭。

VA 面板用蓝色、灰色和橙色分别表示负向、中性和正向效价。唤醒度越高，紫色指示条越亮，图中的颜色也越鲜艳。这些颜色仅用于辅助读图，不代表离散的表情类别，具体结果以坐标和数值为准。

#### 离线视频

https://github.com/user-attachments/assets/6e1c39e4-1625-455d-b44e-e7708266bbb9

红色区域标出激活的面部肌肉，VA 图默认显示最近 5 秒的效价和唤醒度变化轨迹。

如需为自己的视频添加可视化标注且不打开预览窗口，请运行：

```bash
python examples/video_emonet.py --video path/to/input.mp4 --output annotated.mp4 --headless
```

省略 `--headless` 可在处理过程中预览结果。省略 `--output` 时，脚本会在 `input.mp4` 所在目录下保存 `input_seetapsych.mp4`。

### 模块列表

| YAML 路径 | 算法包 |
|---|---|
| [emonet.yml](seetapsych_emo/modules/emonet.yml) | Emotions-SeetaEmoNet |

### SeetaEmoNet

多任务面部情感估计：动作单元（Action Units, AU）、离散表情分类、连续效价-唤醒（Valence-Arousal, VA）维度情感回归。

<div align="center" id="figure-emonet-result">
  <img src="assets/example-emonet.jpg" alt="SeetaEmoNet 可视化：样本人脸上的动作单元、表情与效价-唤醒维度" height="480"/>
  <p><em><strong>图 1</strong> SeetaEmoNet 输出可视化 — 预测得到的动作单元、表情及效价-唤醒维度。</em></p>
</div>

模块配置：[emonet.yml](seetapsych_emo/modules/emonet.yml)

| 算法包名称 | 提供属性 | 依赖属性 |
|---|---|---|
| Emotions-SeetaEmoNet | `face/action_units`, `face/expression`, `face/dimensional_affect` | `face/landmarks` |

**说明**：统一多任务 MAE-ViT 架构，从 5 点对齐后的人脸裁剪图中同时预测 16 个动作单元强度、7 类离散表情以及效价-唤醒连续维度。

**参数**：*(无)*

**模型**

| 名称 | 推荐 |
|---|---|
| seeta-emo-ufanet-2604.safetensors | ✓ |

**输出属性**
- `face/action_units` — [规格定义](https://github.com/seetapsych/seetapsych-attributes#faceaction_units)。
- `face/expression` — [规格定义](https://github.com/seetapsych/seetapsych-attributes#faceexpression)。
- `face/dimensional_affect` — [规格定义](https://github.com/seetapsych/seetapsych-attributes#facedimensional_affect)。

**输出说明**：
- `face/expression`：7 类基本表情及对应置信度 — neutral（中性）、anger（愤怒）、disgust（厌恶）、fear（恐惧）、happy（高兴）、sad（悲伤）、surprise（惊讶）。
- `face/action_units`：16 个面部动作单元及其强度 — AU1、AU2、AU4、AU5、AU6、AU7、AU9、AU10、AU12、AU15、AU17、AU20、AU23、AU24、AU25、AU26。
- `face/dimensional_affect`：效价与唤醒的连续值，以字典形式返回 `{valence: float, arousal: float}`。
