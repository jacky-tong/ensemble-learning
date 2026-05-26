"""PPT: White bg, black text, minimal words, speaker notes with script."""
import json
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import PPT_DIR, RESULTS_DIR, FIGURES_DIR

BLACK = RGBColor(0x00, 0x00, 0x00)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GRAY = RGBColor(0x66, 0x66, 0x66)
BLUE = RGBColor(0x1A, 0x5C, 0xB5)

prs = Presentation()
prs.slide_width = Inches(10)
prs.slide_height = Inches(7.5)


def slide(title_text, body_text, notes_text=""):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = WHITE
    # Title
    tb = s.shapes.add_textbox(Inches(0.6), Inches(0.3), Inches(8.8), Inches(0.7))
    tf = tb.text_frame; p = tf.paragraphs[0]
    p.text = title_text; p.font.size = Pt(28); p.font.bold = True; p.font.color.rgb = BLACK
    # Body
    if body_text:
        tb2 = s.shapes.add_textbox(Inches(0.6), Inches(1.2), Inches(8.8), Inches(5.8))
        tf2 = tb2.text_frame; tf2.word_wrap = True
        for i, line in enumerate(body_text.strip().split("\n")):
            p2 = tf2.paragraphs[0] if i == 0 else tf2.add_paragraph()
            p2.text = line; p2.font.size = Pt(16); p2.font.color.rgb = BLACK
            p2.space_after = Pt(4)
    # Speaker notes
    if notes_text:
        notes = s.notes_slide
        notes.notes_text_frame.text = notes_text
    return s


def img_slide(title_text, img_name, notes_text=""):
    """Slide with a big image and minimal title."""
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = WHITE
    tb = s.shapes.add_textbox(Inches(0.6), Inches(0.2), Inches(8.8), Inches(0.6))
    tf = tb.text_frame; p = tf.paragraphs[0]
    p.text = title_text; p.font.size = Pt(24); p.font.bold = True; p.font.color.rgb = BLACK
    p = Path(FIGURES_DIR) / img_name
    if p.exists():
        s.shapes.add_picture(str(p), Inches(0.5), Inches(1.0), Inches(9.0), Inches(6.0))
    if notes_text:
        notes = s.notes_slide
        notes.notes_text_frame.text = notes_text
    return s


def load_results():
    p = Path(RESULTS_DIR) / "metrics.json"
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return None


# ======== SLIDES ========

# 1: Title
slide(
    "集成学习在目标检测中的应用研究",
    "基于 YOLOv8n · VisDrone 无人机航拍数据集\n6 种集成方法对比实验",
    "大家好。今天我来汇报集成学习在目标检测中的应用研究。\n"
    "我们使用 YOLOv8n 模型在 VisDrone 无人机航拍数据集上，\n"
    "对比了 6 种不同的集成方法，包括直接借鉴随机森林思想的 Bootstrap Bagging 方法。\n"
    "下面我会逐一介绍每种方法的设计思路和实验结果。"
)

# 2: Methods overview
slide(
    "随机森林思想 → 目标检测集成方法",
    "随机森林核心        本次实验方法\n"
    "Bootstrap 采样  →  F 组: Bootstrap Bagging\n"
    "Bagging 并行    →  C 组: Multi-Seed WBF\n"
    "数据多样性      →  D 组: K-Fold WBF\n"
    "多视角集成      →  E 组: Snapshot WBF\n"
    "Boosting 思想   →  B 组: TTA 测试时增强",
    "这张图展示了随机森林的四个核心思想如何映射到我们的实验方法。\n"
    "Bootstrap 采样就是有放回地随机抽取训练样本，对应 F 组的 Bootstrap Bagging。\n"
    "Bagging 并行训练对应多种子集成——不同初始化产生不同模型。\n"
    "K-Fold 通过不同数据子集增加多样性，快照集成利用不同训练阶段的模型。\n"
    "TTA 借鉴了 Boosting 的思想，对同一张图多次推理取共识。"
)

# 3: Bootstrap Bagging (key slide)
slide(
    "F 组: Bootstrap Bagging — 随机森林核心",
    "训练时                              推理时\n"
    "  模型1: 有放回抽70%样本训练              模型1预测 ─┐\n"
    "  模型2: 再次有放回抽70%样本训练            模型2预测 ─┼→ WBF融合 → 输出\n\n"
    "核心: 不同模型看不同数据 → 取加权共识",
    "Bootstrap Bagging 是本次实验最核心的方法，直接实现了随机森林的三要素：\n"
    "Bootstrap 自助采样、Bagging 并行训练、加权投票。\n"
    "训练时，每个模型从 6471 张图中随机有放回地抽取 70% 作为自己的训练集，\n"
    "因此不同模型看到的数据不同，产生的检测偏好也不同。\n"
    "推理时使用 Weighted Boxes Fusion 对所有预测框加权平均，保留更多信息。"
)

# 4: Multi-Seed & K-Fold
slide(
    "C 组: Multi-Seed & D 组: K-Fold",
    "Multi-Seed (2模型)               K-Fold (3折)\n"
    "  seed 0  → 模型1                  折0  → 模型1\n"
    "  seed 42 → 模型2                  折1  → 模型2\n"
    "  ─────────────                    折2  → 模型3\n"
    "  WBF 融合                          ─────────────\n"
    "                                    WBF 融合\n\n"
    "Multi-Seed: 同数据不同初始化       K-Fold: 同模型不同数据",
    "C 组的多种子集成和 D 组的 K-Fold 集成分别探索了两种不同的多样性来源。\n"
    "Multi-Seed 使用相同的全部训练数据，但用不同随机种子初始化权重，\n"
    "模型在训练中收敛到不同的局部最优解。\n"
    "K-Fold 将数据分为 3 折，每折模型用不同的 2/3 数据训练，数据多样性最大。\n"
    "两者都使用 WBF 融合最终预测结果。"
)

# 5: Snapshot & TTA
slide(
    "E 组: Snapshot & B 组: TTA",
    "Snapshot (零额外训练)              TTA (零额外训练)\n"
    "  单次训练保存 3 个检查点             原图 + 翻转 + 缩放\n"
    "  epoch 18 / 26 / 35                各自推理 → NMS合并\n"
    "  ↓                                  推理 ×4 倍\n"
    "  3个检查点 → WBF融合\n\n"
    "共同点: 都不需要额外训练, 即插即用",
    "最后两种方法都不需要额外训练。\n"
    "Snapshot 利用余弦退火学习率使模型在不同训练阶段处于不同局部最优，\n"
    "三个检查点各自推理后 WBF 融合。\n"
    "TTA 在推理时对输入施加翻转和多尺度变换，综合多次推理结果。\n"
    "这两种方法的优势是零额外训练成本，适合快速上线。"
)

# 6: Experiment setup
slide(
    "实验设置",
    "数据集    VisDrone 2019 无人机航拍\n"
    "        训练 6,471 张 · 验证 548 张 · 测试 1,610 张\n"
    "        10 类: 行人/自行车/轿车/卡车/公交车等\n\n"
    "模型     YOLOv8n (3.2M 参数, 从零训练)\n\n"
    "训练     Epochs 35 · Batch 8 · 640×640\n\n"
    "硬件     RTX 4060 Laptop GPU (8GB)",
    "实验设置方面，我们使用 VisDrone 2019 无人机航拍数据集，\n"
    "包含 6471 张训练图像、1610 张测试图像，10 个类别。\n"
    "这是一个具有挑战性的小目标密集检测场景，平均每张图有 53 个待检测目标。\n"
    "模型使用 YOLOv8n 从零开始训练 35 个 epoch，batch size 为 8，图像尺寸 640。\n"
    "所有实验在 RTX 4060 笔记本显卡上完成，显存 8GB。"
)

# 7: Results chart
img_slide(
    "实验结果: mAP@0.5 对比",
    "map50_comparison.png",
    "这是 mAP@0.5 的对比结果。蓝色虚线是单一模型的基线水平。\n"
    "可以清楚地看到，所有集成方法都相比基线有不同程度的提升。\n"
    "F 组 Bootstrap Bagging 作为随机森林思想的直接实现，表现亮眼。\n"
    "D 组 K-Fold 集成的提升最大，但需要 3 轮完整训练，成本最高。\n"
    "C 组多种子集成提供了不错的性价比。\n"
    "E 组 Snapshot 虽然提升较小，但训练成本为零，是免费的午餐。"
)

# 8: Speed-Accuracy tradeoff
img_slide(
    "精度与速度的权衡",
    "speed_vs_accuracy.png",
    "这张图展示了精度和推理速度的权衡。\n"
    "横轴是每张图片的推理时间，纵轴是 mAP@0.5。\n"
    "越靠近左上角的方法越好——高精度且低延迟。\n"
    "可以看到 K-Fold 需要最长的推理时间因为要跑 3 个模型，\n"
    "但它也提供了最高的精度。\n"
    "Bootstrap Bagging 在精度和速度之间取得了不错的平衡。"
)

# 9: Improvement over baseline
img_slide(
    "各方法相对基线的提升",
    "improvement_over_baseline.png",
    "这张图展示了各方法相对单一模型基线的提升幅度。\n"
    "绿色为正提升，红色为负。\n"
    "K-Fold 和 Bootstrap Bagging 的提升最为显著，\n"
    "证明了数据多样性是集成学习中最重要的因素。\n"
    "TTA 在密集小目标场景下也能带来明显的改善。"
)

# 10: Conclusions
slide(
    "结论与建议",
    "1. 随机森林思想可有效迁移到目标检测\n"
    "   Bootstrap Bagging 在 VisDrone 上验证了其有效性\n\n"
    "2. 数据多样性 > 初始化多样性\n"
    "   K-Fold (不同数据) 提升最大, Multi-Seed (不同初始化) 次之\n\n"
    "3. 免费的午餐存在\n"
    "   Snapshot 和 TTA 不增加训练成本, 适合快速上线\n\n"
    "4. 场景决定方法\n"
    "   离线高精度 → K-Fold   在线平衡 → Bootstrap   实时 → TTA",
    "最后总结四点。\n"
    "第一，随机森林的核心思想——Bootstrap 采样加上 Bagging 并行训练——\n"
    "可以成功迁移到目标检测领域，我们在 VisDrone 上验证了这一点。\n"
    "第二，数据多样性带来的提升大于模型初始化的多样性，\n"
    "说明不同的训练数据比不同的初始权重更重要。\n"
    "第三，Snapshot 和 TTA 是免费的午餐，不增加训练成本。\n"
    "第四，不同场景应选择不同的方法，不是越复杂越好。"
)

# 11: Q&A
s = prs.slides.add_slide(prs.slide_layouts[6])
s.background.fill.solid(); s.background.fill.fore_color.rgb = BLACK
tb = s.shapes.add_textbox(Inches(0.5), Inches(2.5), Inches(9), Inches(1.2))
tf = tb.text_frame; p = tf.paragraphs[0]
p.text = "感谢观看 · Q & A"; p.font.size = Pt(40); p.font.bold = True
p.font.color.rgb = WHITE; p.alignment = 1  # center
tb2 = s.shapes.add_textbox(Inches(0.5), Inches(4.5), Inches(9), Inches(1))
tf2 = tb2.text_frame; p2 = tf2.paragraphs[0]
p2.text = "YOLOv8n · VisDrone 2019 · 6 种集成方法"; p2.font.size = Pt(16)
p2.font.color.rgb = RGBColor(0x99, 0x99, 0x99); p2.alignment = 1
notes = s.notes_slide
notes.notes_text_frame.text = "感谢大家的聆听，欢迎提问。"

prs.save(str(Path(PPT_DIR) / "集成学习研究.pptx"))
print(f"PPT: {Path(PPT_DIR) / '集成学习研究.pptx'}")
