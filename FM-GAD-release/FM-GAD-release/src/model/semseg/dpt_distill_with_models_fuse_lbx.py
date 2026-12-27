import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
import random
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel
from model.backbone.dinov2 import DINOv2
from model.util.blocks import FeatureFusionBlock, _make_scratch
from transformers import SamProcessor
from model.semseg.clip_modifie.clip import load as load_clip
# from transformers import CLIPModel
from torchvision.transforms import ToPILImage
from PIL import Image
def _make_fusion_block(features, use_bn, size=None):
    return FeatureFusionBlock(
        features,
        nn.ReLU(False),
        deconv=False,
        bn=use_bn,
        expand=False,
        align_corners=True,
        size=size,
    )

#TD2 521
#MF  757
#GAT 569

class DPTHead(nn.Module):
    def __init__(
        self, 
        nclass,
        in_channels, 
        features=256, 
        use_bn=False, 
        out_channels=[256, 512, 1024, 1024],
    ):
        super(DPTHead, self).__init__()
        
        self.projects = nn.ModuleList([
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channel,
                kernel_size=1,
                stride=1,
                padding=0,
            ) for out_channel in out_channels
        ])
        
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(
                in_channels=out_channels[0],
                out_channels=out_channels[0],
                kernel_size=4,
                stride=4,
                padding=0),
            nn.ConvTranspose2d(
                in_channels=out_channels[1],
                out_channels=out_channels[1],
                kernel_size=2,
                stride=2,
                padding=0),
            nn.Identity(),
            nn.Conv2d(
                in_channels=out_channels[3],
                out_channels=out_channels[3],
                kernel_size=3,
                stride=2,
                padding=1)
        ])
        
        self.scratch = _make_scratch(
            out_channels,
            features,
            groups=1,
            expand=False,
        )
        
        self.scratch.stem_transpose = None
        
        self.scratch.refinenet1 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet2 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet3 = _make_fusion_block(features, use_bn)
        self.scratch.refinenet4 = _make_fusion_block(features, use_bn)

        self.scratch.output_conv = nn.Sequential(
            nn.Conv2d(features, features, kernel_size=3, stride=1, padding=1),
            nn.ReLU(True),
            nn.Conv2d(features, nclass, kernel_size=1, stride=1, padding=0)
        )
    
    def forward(self, out_features, patch_h, patch_w):
        out = []
        for i, x in enumerate(out_features):
            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))
            
            x = self.projects[i](x)
            x = self.resize_layers[i](x)
            
            out.append(x)
        
        layer_1, layer_2, layer_3, layer_4 = out
        
        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)
        
        path_4 = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])        
        path_3 = self.scratch.refinenet3(path_4, layer_3_rn, size=layer_2_rn.shape[2:])
        path_2 = self.scratch.refinenet2(path_3, layer_2_rn, size=layer_1_rn.shape[2:])
        path_1 = self.scratch.refinenet1(path_2, layer_1_rn)
        
        out = self.scratch.output_conv(path_1)
        
        return out

class CrossModalAdaptiveTranslator(nn.Module):
    """
    跨模态自适应翻译器：动态调整特征转换策略
    创新点：根据特征统计信息自适应调整归一化参数
    """

    def __init__(self, in_channels, out_channels, hidden_channels, num_heads=8,
                 use_layernorm=False, use_residual=False,
                 use_mlp_branch=True, use_conv_branch=True, fixed_gate_weight=None):
        super().__init__()
        self.use_residual = use_residual
        # 分支开关（消融用）：True=启用该分支
        self.use_mlp_branch = use_mlp_branch
        self.use_conv_branch = use_conv_branch
        # fixed_gate_weight: None=自适应门控；float=固定权重（MLP 权重为该值，Conv 为 1-该值）
        self.fixed_gate_weight = fixed_gate_weight

        # 多分支特征提取
        self.branch1 = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, out_channels)
        )

        self.branch2 = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_channels),
            nn.GELU(),
            nn.Conv1d(hidden_channels, out_channels, kernel_size=3, padding=1)
        )

        # 自适应门控机制
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(in_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, 2),
            nn.Softmax(dim=-1)
        )

        # 特征统计自适应归一化
        # 改进：InstanceNorm 会抹掉特征的绝对幅值（零均值单位方差），而 MSE 蒸馏依赖幅值，
        # 因此改用 LayerNorm：只对通道维归一化，保留 token 间的相对尺度。
        # A1：use_layernorm=True 用 LayerNorm（保留幅值）；False 用原始 InstanceNorm1d
        if use_layernorm:
            self.instance_norm = nn.LayerNorm(out_channels)
            self._norm_is_ln = True
        else:
            self.instance_norm = nn.InstanceNorm1d(out_channels)
            self._norm_is_ln = False
        self.adaptive_weight = nn.Parameter(torch.ones(1))

    def forward(self, x):
        B, N, C = x.shape

        # 分支1：MLP路径
        out1 = self.branch1(x) if self.use_mlp_branch else None

        # 分支2：卷积路径（需要转置）
        x_conv = x.permute(0, 2, 1)  # [B, C, N]
        out2 = self.branch2(x_conv).permute(0, 2, 1) if self.use_conv_branch else None  # [B, N, out_channels]

        # 融合
        if self.use_mlp_branch and self.use_conv_branch:
            if self.fixed_gate_weight is not None:
                w = self.fixed_gate_weight
                gate_weights = torch.stack([torch.full((B,), w, device=x.device),
                                            torch.full((B,), 1 - w, device=x.device)], dim=-1)
            else:
                gate_weights = self.gate(x_conv)  # [B, 2]
            out = gate_weights[:, 0:1].unsqueeze(1) * out1 + gate_weights[:, 1:2].unsqueeze(1) * out2
        elif self.use_mlp_branch:
            gate_weights = torch.stack([torch.ones((B,), device=x.device),
                                        torch.zeros((B,), device=x.device)], dim=-1)
            out = out1
        else:
            gate_weights = torch.stack([torch.zeros((B,), device=x.device),
                                        torch.ones((B,), device=x.device)], dim=-1)
            out = out2

        # 自适应归一化（LayerNorm 作用在最后一维=通道维）
        if self._norm_is_ln:
            out = self.instance_norm(out)          # LayerNorm 作用在通道维
        else:
            out = out.permute(0, 2, 1)             # InstanceNorm1d 需要 [B, C, N]
            out = self.instance_norm(out)
            out = out.permute(0, 2, 1)

        out = out * self.adaptive_weight
        if self.use_residual:
            # A2：残差回到门控融合结果，缓解归一化的信息损失
            out = out + 0.5 * (gate_weights[:, 0:1].unsqueeze(1) * out1 +
                               gate_weights[:, 1:2].unsqueeze(1) * out2)

        return out

class feature_translator_dropout(nn.Module):
    def __init__(self, in_channels, out_channels, hidden_channels, dropout_rate=0.1):
        super(feature_translator_dropout, self).__init__()
        self.layer = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout_rate),  # 添加Dropout
            nn.Linear(hidden_channels, out_channels)
            # nn.Dropout(dropout_rate)   # 输出层后也可以加
        )
        # 可选：只在一个位置加Dropout
        # self.layer = nn.Sequential(
        #     nn.Linear(in_channels, hidden_channels),
        #     nn.ReLU(),
        #     nn.Dropout(dropout_rate),
        #     nn.Linear(hidden_channels, out_channels)
        # )

    def forward(self, student_feature):
        return self.layer(student_feature)

class feature_translator(nn.Module):
    def __init__(self, in_channels, out_channels, hidden_channels):
        super(feature_translator, self).__init__()
        self.layer = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, out_channels)
        )

    def forward(self, student_feature):
        return self.layer(student_feature)


class LinearAttentionTranslator(nn.Module):
    """
    门控线性注意力翻译器：自适应控制信息流动
    """

    def __init__(self, in_channels, out_channels, hidden_channels=None, dim_head=64, heads=8):
        super().__init__()

        if hidden_channels is None:
            hidden_channels = in_channels

        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5

        # 输入投影
        self.to_qkv = nn.Linear(in_channels, inner_dim * 3, bias=False)

        # 门控机制
        self.gate = nn.Sequential(
            nn.Linear(inner_dim, inner_dim),
            nn.Sigmoid()
        )

        # 上下文增强
        self.context_proj = nn.Linear(inner_dim, inner_dim)

        # 特征选择
        self.feature_select = nn.Sequential(
            nn.Linear(inner_dim * 2, inner_dim),
            nn.GELU(),
            nn.Linear(inner_dim, inner_dim)
        )

        # 输出投影
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, out_channels)
        )

        # LayerNorm
        self.norm = nn.LayerNorm(inner_dim)

    def forward(self, student_feature):
        B, N, C = student_feature.shape

        # 生成Q, K, V
        qkv = self.to_qkv(student_feature).chunk(3, dim=-1)
        q, k, v = map(lambda t: t.reshape(B, N, self.heads, -1).transpose(1, 2), qkv)

        # 线性注意力
        k = k.softmax(dim=-1)
        context = torch.einsum('bhnd,bhne->bhde', k, v)
        out = torch.einsum('bhnd,bhde->bhne', q, context)
        out = out.transpose(1, 2).reshape(B, N, -1)

        # 门控机制
        gate_value = self.gate(out)
        out = out * gate_value

        # 上下文增强
        context_feat = self.context_proj(context.reshape(B, self.heads, -1)).reshape(B, self.heads, -1)
        context_feat = context_feat.unsqueeze(2).expand(-1, -1, N, -1).reshape(B, N, -1)

        # 特征选择
        combined = torch.cat([out, context_feat], dim=-1)
        out = self.feature_select(combined)
        out = self.norm(out + out)  # 残差连接

        # 输出投影
        out = self.to_out(out)

        return out

class AttentionFusion(nn.Module):
    """注意力特征融合模块"""

    def __init__(self, in_channels, out_channels, spatial_channel_attn=False):
        super().__init__()
        self.spatial_channel_attn = spatial_channel_attn
        # 通道注意力
        if spatial_channel_attn:
            # A5：去掉全局池化，用逐点卷积算通道注意力，保留空间位置信息
            self.channel_attention = nn.Sequential(
                nn.Conv2d(in_channels, in_channels // 8, kernel_size=1),
                nn.ReLU(),
                nn.Conv2d(in_channels // 8, in_channels, kernel_size=1),
                nn.Sigmoid()
            )
        else:
            self.channel_attention = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(in_channels, in_channels // 8, kernel_size=1),
                nn.ReLU(),
                nn.Conv2d(in_channels // 8, in_channels, kernel_size=1),
                nn.Sigmoid()
            )

        # 空间注意力
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 8, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 8, 1, kernel_size=1),
            nn.Sigmoid()
        )

        # 降维卷积
        self.reduce_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # 通道注意力
        ca_weight = self.channel_attention(x)
        x_ca = x * ca_weight

        # 空间注意力
        sa_weight = self.spatial_attention(x_ca)
        x_sa = x_ca * sa_weight

        # 降维
        out = self.reduce_conv(x_sa)
        return out

class LayerwiseFusion(nn.Module):
    """A7：分层独立降维 + 跨层注意力融合

    与 AttentionFusion 的区别：
      AttentionFusion: 4 层 concat[1536] → 整体注意力 → 降维[384]
      LayerwiseFusion: 4 层各自降维[384] → 跨层注意力加权融合 → [384]
    优点：每层保留独立性、参数更少、可解释（能看每层权重）
    """

    def __init__(self, in_dim, embed_dim, num_heads=8, drop=0.0):
        super().__init__()
        import torch.nn as nn_  # 局部别名
        # 4 个独立投影（各自 in_dim -> embed_dim）
        self.layer_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_dim, embed_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(embed_dim),
                nn.ReLU(inplace=True)
            ) for _ in range(4)
        ])
        # 跨层注意力：query = 最深层，key/value = 4 层堆叠后展平
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads,
                                                dropout=drop, batch_first=True)
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        # 可学习门控（便于消融观察各层权重）
        self.layer_gate = nn.Parameter(torch.ones(4) / 4)

    def forward(self, feat_maps):
        # feat_maps: list of [B, C, H, W]，4 层
        B, _, H, W = feat_maps[0].shape
        proj = [proj_fm(fm) for proj_fm, fm in zip(self.layer_projs, feat_maps)]  # 各 [B,E,H,W]
        # 加权求和（分层门控）
        gate = torch.softmax(self.layer_gate, dim=0) * len(proj)
        fused_sum = sum(g * p for g, p in zip(gate, proj))                        # [B,E,H,W]
        # 跨层注意力：q = 最深层, kv = 4 层展平后的 token
        q = proj[-1].flatten(2).permute(0, 2, 1)                                  # [B,N,E]
        kv = torch.stack([p.flatten(2).permute(0, 2, 1) for p in proj], dim=1)    # [B,4,N,E]
        kv = kv.reshape(B, 4 * H * W, -1)                                         # [B,4N,E]
        attn_out, _ = self.cross_attn(self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv))
        attn_out = attn_out.permute(0, 2, 1).reshape(B, -1, H, W)                 # [B,E,H,W]
        out = fused_sum + attn_out                                                # 残差
        return out


# GL
class MomentumQueue:
    """动量队列（MoCo风格）用于存储专家特征"""

    def __init__(self, queue_size=16384, feature_dim=256, temp=0.07, momentum=0.999):
        """
        Args:
            queue_size: 队列大小
            feature_dim: 特征维度（投影后的维度）
            temp: 温度参数
            momentum: 动量更新系数
        """
        self.queue_size = queue_size
        self.feature_dim = feature_dim
        self.temp = temp
        self.momentum = momentum

        # 初始化队列（随机初始化后归一化）
        self.queue = torch.randn(queue_size, feature_dim)
        self.queue = F.normalize(self.queue, dim=-1)

        # 队列指针
        self.ptr = 0

    @torch.no_grad()
    def update(self, features):
        """
        更新队列
        Args:
            features: [B, N, D] 或 [B, D] 特征，其中D必须等于feature_dim
        """
        # 如果是patch级别的特征，展平处理
        if features.dim() == 3:
            B, N, D = features.shape
            features = features.reshape(-1, D)  # [B*N, D]

        # 确保特征维度匹配
        if features.shape[-1] != self.feature_dim:
            raise ValueError(f"Feature dimension {features.shape[-1]} doesn't match queue dimension {self.feature_dim}")

        features = F.normalize(features, dim=-1)

        # 批量更新队列
        num_features = features.shape[0]
        for i in range(num_features):
            # 存入队列
            self.queue[self.ptr] =(1-self.momentum) * features[i].cpu()+self.queue[self.ptr] * self.momentum
            self.ptr = (self.ptr + 1) % self.queue_size

    def contrastive_loss(self, student_features, positive_features=None, return_logits=False):
        """
        对比学习损失（InfoNCE）

        Args:
            student_features: [B, N, D] 或 [B, D] 学生特征，D必须等于feature_dim
            positive_features: [B, N, D] 正样本特征
            return_logits: 是否返回logits用于分析

        Returns:
            loss: 对比损失
        """
        # 展平
        if student_features.dim() == 3:
            B, N, D = student_features.shape
            student_flat = student_features.reshape(-1, D)  # [B*N, D]
        else:
            student_flat = student_features
            B, N = 1, len(student_features)

        # 确保特征维度匹配
        if student_flat.shape[-1] != self.feature_dim:
            raise ValueError(
                f"Student feature dimension {student_flat.shape[-1]} doesn't match queue dimension {self.feature_dim}")

        # 归一化
        student_norm = F.normalize(student_flat, dim=-1)  # [M, D]
        queue_norm = self.queue.to(student_norm.device)  # [Q, D]

        # 获取正样本
        if positive_features is not None:
            if positive_features.dim() == 3:
                B, N, D = positive_features.shape
                pos_flat = positive_features.reshape(-1, D)
            else:
                pos_flat = positive_features

            if pos_flat.shape[-1] != self.feature_dim:
                raise ValueError(
                    f"Positive feature dimension {pos_flat.shape[-1]} doesn't match queue dimension {self.feature_dim}")

            pos_norm = F.normalize(pos_flat, dim=-1)  # [M, D]
            # 正样本相似度
            pos_sim = (student_norm * pos_norm).sum(dim=-1) / self.temp  # [M]
        else:
            # 如果没有提供正样本，使用学生特征与队列中最近邻作为正样本
            sim_matrix = student_norm @ queue_norm.T  # [M, Q]
            pos_sim, pos_idx = sim_matrix.max(dim=-1)  # [M]
            pos_sim = pos_sim / self.temp

        # 负样本相似度：学生特征 vs 队列中所有特征
        neg_sim = student_norm @ queue_norm.T / self.temp  # [M, Q]

        # 构建logits: [正样本, 负样本1, 负样本2, ...]
        logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)  # [M, 1+Q]

        # 标签：正样本在第0个位置
        labels = torch.zeros(len(student_flat), dtype=torch.long, device=student_norm.device)

        # 计算损失
        loss = F.cross_entropy(logits, labels)

        if return_logits:
            return loss, logits
        return loss

    def to(self, device):
        """移动队列到指定设备"""
        self.queue = self.queue.to(device)
        return self

class CosineDistillLoss(nn.Module):
    """余弦相似度蒸馏损失"""
    def __init__(self, temperature=0.1, use_mse_fallback=False):
        super().__init__()
        self.temperature = temperature
        self.use_mse_fallback = use_mse_fallback
        
    def forward(self, student_features, teacher_features):
        """
        Args:
            student_features: [B, N, D] 或 [B, D]
            teacher_features: [B, N, D] 或 [B, D]
        """
        # 归一化
        student_norm = F.normalize(student_features, dim=-1)
        teacher_norm = F.normalize(teacher_features, dim=-1)
        
        # 余弦相似度
        cos_sim = (student_norm * teacher_norm).sum(dim=-1)
        
        # 损失 = 1 - 余弦相似度（范围0~2）
        loss = (1 - cos_sim).mean()
        
        # 可选：添加MSE作为辅助损失
        if self.use_mse_fallback:
            mse_loss = F.mse_loss(student_features, teacher_features)
            loss = 0.7 * loss + 0.3 * mse_loss
            
        return loss

class HybridDistillLoss(nn.Module):
    """混合蒸馏损失：MSE + 余弦相似度

    mode='hybrid'  混合（默认，alpha 控制余弦占比）
    mode='mse'     A：只用归一化 MSE 项
    mode='cos'     B：只用余弦项 1 - cos
    """
    def __init__(self, alpha=0.5, normalize_mse=False, mode='hybrid'):
        super().__init__()
        self.alpha = alpha
        self.normalize_mse = normalize_mse     # A3：True 时 MSE 按教师尺度过一化
        self.mode = mode
        
    def forward(self, student_features, teacher_features):
        # 余弦距离损失
        student_norm = F.normalize(student_features, dim=-1)
        teacher_norm = F.normalize(teacher_features, dim=-1)
        cos_sim = (student_norm * teacher_norm).sum(dim=-1)
        loss_cosine = (1 - cos_sim).mean()
        
        # MSE 损失（改进：按教师特征尺度归一化，避免与 cosine 项量纲不一致）
        # 原来直接 F.mse_loss 会随特征幅值平方变化，实测常常远大于 cosine 项，
        # 导致 0.5/0.5 的加权退化成"纯 MSE"。这里除以教师特征的均方幅值做归一化。
        loss_mse = F.mse_loss(student_features, teacher_features)
        if self.normalize_mse:
            scale = teacher_features.pow(2).mean().detach().clamp(min=1e-6)
            loss_mse = loss_mse / scale

        # 按模式组合
        if self.mode == 'mse':
            loss = loss_mse                       # A：仅 MSE
        elif self.mode == 'cos':
            loss = loss_cosine                    # B：仅余弦
        else:
            loss = self.alpha * loss_cosine + (1 - self.alpha) * loss_mse
        return loss


class DPT(nn.Module):
    #gl
    def __init__(
            self,
            encoder_size='small',
            nclass=21,
            features=128,
            out_channels=[96, 192, 384, 768],
            use_bn=False,
            size=518,
            hidden_layer_dim_for_translator=1024,
            # 新增参数
            use_momentum_queue=True,
            queue_size=16384,
            contrastive_temp=0.07,
            distill_loss_type='hybrid',  # 'mse'关掉TD2, 'cosine', 'hybrid'打开TD2
            hybrid_alpha=0.5,
            use_contrastive=True,
            contrastive_weight=0.5,
            use_clip_expert=True,   # False = 轻量版：去掉 CLIP 教师（省 427.6M 参数）
            use_mf=True,            # False = 关 MF（多阶段融合），只用最深一层特征
            use_gat=True,           # False = 关 GAT，翻译器退回普通 MLP
            mf_layer_weights=False, # True = MF 增加分层可学习权重（更细粒度的尺度选择）
            gat_layernorm=False,    # A1：GAT 归一化层用 LayerNorm（默认 InstanceNorm1d）
            gat_residual=False,     # A2：GAT 加残差
            td2_normalize=False,    # A3：TD2 的 MSE 项做尺度归一化
            mf_spatial_attn=False,  # A5：MF 通道注意力保留空间信息（去掉全局池化）
            mf_residual=False,      # A6：MF 融合特征与最深层特征做残差
            mf_layerwise=False,     # A7：MF 改用分层独立降维 + 跨层注意力
            td2_mode='hybrid',      # A/B：'hybrid' | 'mse' | 'cos'
            gat_single_branch=False,  # C：GAT 用单分支投影层替代门控双分支
            gat_use_mlp=True,       # 消融：GAT 是否用 MLP（全局）分支
            gat_use_conv=True,      # 消融：GAT 是否用 Conv1d（局部）分支
            gat_fixed_gate=None,    # 消融：None=自适应门控；float=固定权重(MLP 权重)
            distill_only_clip=False,  # 消融：蒸馏只用 CLIP 专家（禁用 DINO 蒸馏项）
            random_teacher_feature=False,  # 消融：教师特征换成随机特征（无信息对照）
    ):
        self.use_clip_expert = use_clip_expert
        self.use_mf = use_mf
        self.use_gat = use_gat
        self.mf_layer_weights = mf_layer_weights
        self.gat_layernorm = gat_layernorm
        self.gat_residual = gat_residual
        self.td2_normalize = td2_normalize
        self.mf_spatial_attn = mf_spatial_attn
        self.mf_residual = mf_residual
        self.mf_layerwise = mf_layerwise
        self.td2_mode = td2_mode
        self.gat_single_branch = gat_single_branch
        self.gat_use_mlp = gat_use_mlp
        self.gat_use_conv = gat_use_conv
        self.gat_fixed_gate = gat_fixed_gate
        self.distill_only_clip = distill_only_clip
        self.random_teacher_feature = random_teacher_feature
        super(DPT, self).__init__()

        self.intermediate_layer_idx = {
            'small': [2, 5, 8, 11],
            'base': [2, 5, 8, 11],
            'large': [4, 11, 17, 23],
            'giant': [9, 19, 29, 39]
        }
        # # # 1. 定义 backbone
        self.backbone = DINOv2(model_name=encoder_size)
        # 2. 获取 embed_dim（关键！）
        self.embed_dim = self.backbone.embed_dim

        # 4. 定义其他模块
        self.head = DPTHead(nclass, self.embed_dim, features, use_bn, out_channels=out_channels)
        self.encoder_size = encoder_size
        self.backbone = DINOv2(model_name=encoder_size)
        self.embed_dim = self.backbone.embed_dim
        self.head = DPTHead(nclass, self.backbone.embed_dim, features, use_bn, out_channels=out_channels)

        # DINO teacher
        self.Dino_teacher_model = DINOv2(model_name='small')
        state_dict = torch.load('./pretrained/dinov2_small.pth')
        self.Dino_teacher_model.load_state_dict(state_dict)
        self.Dino_teacher_dim = self.Dino_teacher_model.embed_dim

        # CLIP teacher（轻量版不创建）
        if use_clip_expert:
            self.clip_model, _ = load_clip("ViT-L/14", device="cuda")
        else:
            self.clip_model = None

        # Frozen teacher model
        for param in self.Dino_teacher_model.parameters():
            param.requires_grad = False
        if self.clip_model is not None:
            for param in self.clip_model.parameters():
                param.requires_grad = False

        self.patch_num = size // 14

        # # Feature translators
        # self.feature_translator_for_dino = feature_translator(
        #     self.embed_dim, self.Dino_teacher_dim, hidden_layer_dim_for_translator
        # )
        # self.feature_translator_for_clip = feature_translator(
        #     self.embed_dim, 1024, hidden_layer_dim_for_translator
        # )

        # self.feature_translator_dino = feature_translator(
        #     self.Dino_teacher_dim, self.Dino_teacher_dim, hidden_layer_dim_for_translator
        # )
        # self.feature_translator_clip = feature_translator(
        #     1024, 1024, hidden_layer_dim_for_translator
        # )

        # lbx将Feature translators改为CrossModalAdaptiveTranslator GAT
        if self.use_gat:
            if self.gat_single_branch:
                # C：单分支投影层（一层线性），替代门控双分支
                self.feature_translator_for_dino = nn.Linear(
                    self.embed_dim, self.Dino_teacher_dim
                )
            else:
                self.feature_translator_for_dino = CrossModalAdaptiveTranslator(
                    self.embed_dim, self.Dino_teacher_dim, hidden_layer_dim_for_translator,
                    use_layernorm=self.gat_layernorm, use_residual=self.gat_residual,
                    use_mlp_branch=self.gat_use_mlp, use_conv_branch=self.gat_use_conv,
                    fixed_gate_weight=self.gat_fixed_gate
                )
        else:
            # 关 GAT：翻译器退回普通两层 MLP
            self.feature_translator_for_dino = feature_translator(
                self.embed_dim, self.Dino_teacher_dim, hidden_layer_dim_for_translator
            )
        self.feature_translator_for_clip = (
            CrossModalAdaptiveTranslator(self.embed_dim, 1024, hidden_layer_dim_for_translator,
                                         use_layernorm=self.gat_layernorm,
                                         use_residual=self.gat_residual)
            if use_clip_expert else None
        )

        # Projection layers
        self.project_dino = nn.Linear(self.Dino_teacher_dim, self.embed_dim)
        self.project_clip = nn.Linear(1024, self.embed_dim) if use_clip_expert else None

        # ========== 新增：动量队列和损失函数配置 ==========
        self.use_momentum_queue = use_momentum_queue
        self.use_contrastive = use_contrastive
        self.contrastive_weight = contrastive_weight

        # 设置对比学习特征的维度（投影后的维度）
        self.contrastive_feature_dim = 256  # 固定为256维

        # 专家特征原始维度（DINO + CLIP拼接）
        self.expert_feature_dim = self.Dino_teacher_dim + (1024 if use_clip_expert else 0)

        # ========== 初始化蒸馏损失函数 ==========
        self.distill_loss_type = distill_loss_type
        if distill_loss_type == 'mse':
            self.distill_loss_fn = nn.MSELoss()
        elif distill_loss_type == 'cosine':
            self.distill_loss_fn = CosineDistillLoss(temperature=0.1)
        elif distill_loss_type == 'hybrid':
            self.distill_loss_fn = HybridDistillLoss(alpha=hybrid_alpha,
                                                     normalize_mse=self.td2_normalize,
                                                     mode=self.td2_mode)
        else:
            # 默认使用MSE
            self.distill_loss_fn = nn.MSELoss()

        # 初始化动量队列
        if use_momentum_queue:
            self.momentum_queue = MomentumQueue(
                queue_size=queue_size,
                feature_dim=self.contrastive_feature_dim,  # 使用256维
                temp=contrastive_temp
            )

        # 可选的对比损失投影头（投影到256维）
        self.contrastive_proj = nn.Sequential(
            nn.Linear(self.expert_feature_dim, self.expert_feature_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.expert_feature_dim // 2, self.contrastive_feature_dim),
            nn.ReLU(),
            nn.Linear(self.contrastive_feature_dim, self.contrastive_feature_dim)
        )
        # 在 __init__ 中添加
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(self.embed_dim * 4, self.embed_dim, kernel_size=1),
            nn.BatchNorm2d(self.embed_dim),
            nn.ReLU(inplace=True)
        )
        # lbx在fusion_conv加入注意力
        # 3. 定义特征融合模块（现在可以使用 self.embed_dim）
        if self.use_mf:
            if self.mf_layerwise:
                # A7：分层融合（输入是 4 个独立特征图，不再是 concat）
                self.fusion_conv = LayerwiseFusion(self.embed_dim, self.embed_dim)
                self.mf_layer_scale = None
            else:
                self.fusion_conv = AttentionFusion(self.embed_dim * 4, self.embed_dim,
                                                   spatial_channel_attn=self.mf_spatial_attn)
            if self.mf_layer_weights and not self.mf_layerwise:
                # 分层可学习权重：在 concat 之前对 4 层特征做加权，让网络自行决定各层贡献
                self.mf_layer_scale = nn.Parameter(torch.ones(4))
        else:
            self.fusion_conv = None      # 关 MF：直接用最深一层特征

    def lock_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def _compute_loss_dino_only(self, x, student_dino_feature, out):
        """轻量版（use_clip_expert=False）的损失：只用 DINO 专家做蒸馏 + 对比。"""
        with torch.no_grad():
            if self.random_teacher_feature:
                # 消融：教师特征换成随机高斯噪声（与真实 DINO 特征同形状）
                dino_feature = torch.randn_like(student_dino_feature.detach())
            else:
                dino_feature = self.Dino_teacher_model.get_intermediate_layers(
                    x, self.intermediate_layer_idx['small']
                )[-1]

        distill_loss = self.distill_loss_fn(student_dino_feature, dino_feature)

        contrastive_loss = torch.tensor(0.0, device=x.device)
        if self.use_contrastive and self.use_momentum_queue:
            student_proj = self.contrastive_proj(student_dino_feature)
            expert_proj = self.contrastive_proj(dino_feature)
            contrastive_loss = self.momentum_queue.contrastive_loss(
                student_proj, positive_features=expert_proj)
            with torch.no_grad():
                self.momentum_queue.update(expert_proj)
        return out, distill_loss, contrastive_loss

    # GL修改 dpt_distill_with_models_fuse_lbx.py 中的 get_expert_features 方法
    def get_expert_features(self, x, x_clip):
        """获取专家特征（DINO + CLIP拼接）"""
        with torch.no_grad():
            dino_features = self.Dino_teacher_model.get_intermediate_layers(
                x, self.intermediate_layer_idx['small']
            )
            dino_feature = dino_features[-1]  # [B, N, 768]

            # ========== 修复CLIP特征提取 ==========
            # CLIP模型可能返回的是特征图，需要全局池化或正确提取patch特征
            clip_output = self.clip_model.encode_image(x_clip)

            clip_feature = clip_output

            # 处理不同的输出格式
            if isinstance(clip_output, (tuple, list)):
                clip_output = clip_output[0]  # 如果是tuple，取第一个

            # 检查clip_output的维度
            if clip_output.dim() == 4:
                # 如果是特征图 [B, C, H, W] -> 全局平均池化
                clip_features = clip_output.mean(dim=[2, 3])  # [B, C]
            elif clip_output.dim() == 3:
                # 如果是序列 [B, N, C]
                clip_features = clip_output.mean(dim=1)  # [B, C]
            elif clip_output.dim() == 2:
                # 已经是全局特征 [B, C]
                clip_features = clip_output
            else:
                raise ValueError(f"Unexpected clip_output dimension: {clip_output.shape}")

            # 确保clip_features是2维 [B, C]
            clip_features = clip_features.float()  # [B, 1024] 或 [B, C]

            # 扩展到与patch数量相同
            B, N, _ = dino_feature.shape
            clip_feature_expanded = clip_features.unsqueeze(1).expand(B, N, -1)  # [B, N, C]

        # 拼接专家特征
        expert_features = torch.cat([dino_feature, clip_feature_expanded], dim=-1)
        return expert_features, dino_feature, clip_feature # clip_feature_expanded

    # GL
    def get_student_expert_features(self, student_dino_feature, student_clip_feature):
        """获取学生投影后的专家特征（用于对比学习）

        Args:
            student_dino_feature: [B, N_dino, 768]
            student_clip_feature: [B, N_clip, 1024]
        """
        # 确保序列长度一致
        if student_dino_feature.shape[1] != student_clip_feature.shape[1]:
            # 如果长度不一致，插值对齐
            B = student_dino_feature.shape[0]
            target_n = student_dino_feature.shape[1]
            target_h = int(target_n ** 0.5)
            target_w = target_h

            clip_n = student_clip_feature.shape[1]
            clip_h = int(clip_n ** 0.5)
            clip_w = clip_h

            clip_map = student_clip_feature.permute(0, 2, 1).reshape(B, -1, clip_h, clip_w)
            clip_resized = F.interpolate(
                clip_map,
                size=(target_h, target_w),
                mode='bilinear',
                align_corners=True
            )
            student_clip_aligned = clip_resized.reshape(B, -1, target_n).permute(0, 2, 1)
            student_expert = torch.cat([student_dino_feature, student_clip_aligned], dim=-1)
        else:
            student_expert = torch.cat([student_dino_feature, student_clip_feature], dim=-1)

        return student_expert

    # GL修改 dpt_distill_with_models_fuse_lbx.py 中的 forward 方法
    # 在 forward 方法中，计算 target_h 和 target_w
    def forward(self, x, compute_loss=False):
        patch_h, patch_w = x.shape[-2] // 14, x.shape[-1] // 14

        # 学生特征提取
        features = self.backbone.get_intermediate_layers(
            x, self.intermediate_layer_idx[self.encoder_size]
        )

        B = x.shape[0]
        if self.use_mf:
            # MF 开：4 层特征转 2D 后拼接，经 AttentionFusion 融合
            feat_maps = []
            _scales = None
            if getattr(self, 'mf_layer_weights', False) and hasattr(self, 'mf_layer_scale'):
                _scales = torch.softmax(self.mf_layer_scale, dim=0) * len(features)   # 归一化后保持量级
            for _i, feat in enumerate(features):
                n = feat.shape[1]
                h = w = int(n ** 0.5)
                feat_map = feat.permute(0, 2, 1).reshape(B, -1, h, w)
                if _scales is not None:
                    feat_map = feat_map * _scales[_i]
                feat_maps.append(feat_map)
            if self.mf_layerwise:
                fused_feat = self.fusion_conv(feat_maps)   # A7：传 4 个特征图
            else:
                concat_feat = torch.cat(feat_maps, dim=1)  # [B, E*4, H, W]
                fused_feat = self.fusion_conv(concat_feat) # [B, E, H, W]
            student_feature = fused_feat.flatten(2).permute(0, 2, 1)
            if self.mf_residual:
                # A6：残差到最深层特征，保证 MF 不劣于"只用最深层"
                student_feature = student_feature + features[-1]
        else:
            # MF 关：只用最深一层特征
            student_feature = features[-1]

        # student_feature = features[-1]  # [B, N_student, 384]

        student_dino_feature = self.feature_translator_for_dino(student_feature)

        if self.use_clip_expert:
            # CLIP输入分辨率（固定为224x224）
            x_clip = F.interpolate(x, (224, 224), mode='bilinear', align_corners=True)

            # 提取CLIP特征
            student_clip_feature_raw = self.backbone.get_intermediate_layers(
                x_clip, self.intermediate_layer_idx[self.encoder_size]
            )[-1]  # [B, 256, 384]

            # 翻译特征到专家空间
            student_clip_feature = self.feature_translator_for_clip(student_clip_feature_raw)  # [B, 256, 1024]
        else:
            x_clip = None
            student_clip_feature = None



        # ========== 计算空间维度 ==========
        B = x.shape[0]

        # 计算学生特征的空间尺寸
        student_n = student_feature.shape[1]  # 529 for 322x322
        target_h = int(student_n ** 0.5)  # 23
        target_w = target_h  # 23 (假设是正方形)

        # 计算CLIP特征的空间尺寸
        if self.use_clip_expert:
            clip_n = student_clip_feature.shape[1]  # 256 for 224x224
            clip_h = int(clip_n ** 0.5)  # 16
            clip_w = clip_h  # 16
        else:
            clip_h = clip_w = None

        # ========== 对齐CLIP特征的空间维度 ==========
        # Reshape为2D特征图（轻量版跳过 CLIP 支路）
        if self.use_clip_expert:
            student_clip_map = student_clip_feature.permute(0, 2, 1).reshape(B, 1024, clip_h, clip_w)

            # 双线性插值到目标尺寸
            student_clip_map_resized = F.interpolate(
                student_clip_map,
                size=(target_h, target_w),
                mode='bilinear',
                align_corners=True
            )  # [B, 1024, 23, 23]

            # Reshape回序列格式
            student_clip_aligned = student_clip_map_resized.reshape(B, 1024, -1).permute(0, 2, 1)
            student_clip_aligned = self.project_clip(student_clip_aligned)  # [B, 529, 384]
        else:
            student_clip_aligned = None

        # 投影回学生特征空间
        student_dino_feature_aligned = self.project_dino(student_dino_feature)  # [B, 529, 384]

        # 特征融合（轻量版用 DINO 支路补足 CLIP 的权重）
        if self.use_clip_expert:
            fused_feature = 0.8 * student_feature + 0.1 * (student_dino_feature_aligned + student_clip_aligned)
        else:
            fused_feature = 0.8 * student_feature + 0.2 * student_dino_feature_aligned
        features = list(features)
        features[-1] = fused_feature
        features = tuple(features)

        # 解码器
        out = self.head(features, patch_h, patch_w)
        out = F.interpolate(out, (patch_h * 14, patch_w * 14), mode='bilinear', align_corners=True)

        if compute_loss:
            if not self.use_clip_expert:
                return self._compute_loss_dino_only(x, student_dino_feature, out)

            # 获取专家特征
            expert_features, dino_feature, clip_feature = self.get_expert_features(x, x_clip)

            # 对齐CLIP学生特征用于损失计算
            student_clip_map_for_loss = student_clip_feature.permute(0, 2, 1).reshape(B, 1024, clip_h, clip_w)
            student_clip_map_resized_for_loss = F.interpolate(
                student_clip_map_for_loss,
                size=(target_h, target_w),
                mode='bilinear',
                align_corners=True
            )
            student_clip_aligned_for_loss = student_clip_map_resized_for_loss.reshape(B, 1024, -1).permute(0, 2,
                                                                                                           1)  # [B, 529, 1024]

            # 确保专家CLIP特征也对齐
            # 检查 clip_feature 的维度
            if clip_feature.shape[1] != student_clip_aligned_for_loss.shape[1]:
                clip_feature_n = clip_feature.shape[1]
                clip_feature_h = int(clip_feature_n ** 0.5)
                clip_feature_w = clip_feature_h

                clip_feature_map = clip_feature.permute(0, 2, 1).reshape(B, -1, clip_feature_h, clip_feature_w)
                clip_feature_resized = F.interpolate(
                    clip_feature_map,
                    size=(target_h, target_w),
                    mode='bilinear',
                    align_corners=True
                )
                clip_feature_aligned = clip_feature_resized.reshape(B, -1, target_h * target_w).permute(0, 2, 1)
            else:
                clip_feature_aligned = clip_feature

            # 获取学生专家特征
            student_expert_features = self.get_student_expert_features(
                student_dino_feature,  # [B, 529, 768]
                student_clip_aligned_for_loss  # [B, 529, 1024]
            )

            # dino_feature = self.feature_translator_dino(dino_feature)
            # clip_feature_aligned = self.feature_translator_clip(clip_feature_aligned)

            # 计算蒸馏损失
            loss_dino = self.distill_loss_fn(student_dino_feature, dino_feature)
            loss_clip = self.distill_loss_fn(student_clip_aligned_for_loss, clip_feature_aligned)
            if self.distill_only_clip:
                # 消融：蒸馏只用 CLIP 专家，禁用 DINO 蒸馏项（等价于“换蒸馏目标为 CLIP”）
                distill_loss = loss_clip
            else:
                distill_loss = (loss_dino + loss_clip) / 2

            # 对比学习损失
            contrastive_loss = torch.tensor(0.0, device=x.device)

            if self.use_contrastive and self.use_momentum_queue:
                # 投影到对比学习空间
                student_expert_proj = self.contrastive_proj(student_expert_features)

                # 专家特征对齐
                expert_aligned = expert_features
                if expert_features.shape[1] != student_expert_features.shape[1]:
                    expert_n = expert_features.shape[1]
                    expert_h = int(expert_n ** 0.5)
                    expert_w = expert_h

                    expert_map = expert_features.permute(0, 2, 1).reshape(B, -1, expert_h, expert_w)
                    expert_resized = F.interpolate(
                        expert_map,
                        size=(target_h, target_w),
                        mode='bilinear',
                        align_corners=True
                    )
                    expert_aligned = expert_resized.reshape(B, -1, target_h * target_w).permute(0, 2, 1)

                expert_proj = self.contrastive_proj(expert_aligned)

                # 计算对比损失
                contrastive_loss = self.momentum_queue.contrastive_loss(
                    student_expert_proj,
                    positive_features=expert_proj
                )

                # 更新队列
                with torch.no_grad():
                    expert_features_to_store = self.contrastive_proj(expert_aligned)
                    self.momentum_queue.update(expert_features_to_store)

            # 总损失
            if self.use_contrastive:
                total_loss = distill_loss + self.contrastive_weight * contrastive_loss
                # total_loss = distill_loss
            else:
                total_loss = distill_loss

            return out, distill_loss, contrastive_loss

        return out


