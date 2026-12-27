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
    

    def __init__(self, in_channels, out_channels, hidden_channels, num_heads=8,
                 use_layernorm=False, use_residual=False,
                 use_mlp_branch=True, use_conv_branch=True, fixed_gate_weight=None):
        super().__init__()
        self.use_residual = use_residual

        self.use_mlp_branch = use_mlp_branch
        self.use_conv_branch = use_conv_branch

        self.fixed_gate_weight = fixed_gate_weight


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


        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(in_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, 2),
            nn.Softmax(dim=-1)
        )





        if use_layernorm:
            self.instance_norm = nn.LayerNorm(out_channels)
            self._norm_is_ln = True
        else:
            self.instance_norm = nn.InstanceNorm1d(out_channels)
            self._norm_is_ln = False
        self.adaptive_weight = nn.Parameter(torch.ones(1))

    def forward(self, x):
        B, N, C = x.shape


        out1 = self.branch1(x) if self.use_mlp_branch else None


        x_conv = x.permute(0, 2, 1)
        out2 = self.branch2(x_conv).permute(0, 2, 1) if self.use_conv_branch else None


        if self.use_mlp_branch and self.use_conv_branch:
            if self.fixed_gate_weight is not None:
                w = self.fixed_gate_weight
                gate_weights = torch.stack([torch.full((B,), w, device=x.device),
                                            torch.full((B,), 1 - w, device=x.device)], dim=-1)
            else:
                gate_weights = self.gate(x_conv)
            out = gate_weights[:, 0:1].unsqueeze(1) * out1 + gate_weights[:, 1:2].unsqueeze(1) * out2
        elif self.use_mlp_branch:
            gate_weights = torch.stack([torch.ones((B,), device=x.device),
                                        torch.zeros((B,), device=x.device)], dim=-1)
            out = out1
        else:
            gate_weights = torch.stack([torch.zeros((B,), device=x.device),
                                        torch.ones((B,), device=x.device)], dim=-1)
            out = out2


        if self._norm_is_ln:
            out = self.instance_norm(out)
        else:
            out = out.permute(0, 2, 1)
            out = self.instance_norm(out)
            out = out.permute(0, 2, 1)

        out = out * self.adaptive_weight
        if self.use_residual:

            out = out + 0.5 * (gate_weights[:, 0:1].unsqueeze(1) * out1 +
                               gate_weights[:, 1:2].unsqueeze(1) * out2)

        return out

class feature_translator_dropout(nn.Module):
    def __init__(self, in_channels, out_channels, hidden_channels, dropout_rate=0.1):
        super(feature_translator_dropout, self).__init__()
        self.layer = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_channels, out_channels)

        )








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
    

    def __init__(self, in_channels, out_channels, hidden_channels=None, dim_head=64, heads=8):
        super().__init__()

        if hidden_channels is None:
            hidden_channels = in_channels

        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5


        self.to_qkv = nn.Linear(in_channels, inner_dim * 3, bias=False)


        self.gate = nn.Sequential(
            nn.Linear(inner_dim, inner_dim),
            nn.Sigmoid()
        )


        self.context_proj = nn.Linear(inner_dim, inner_dim)


        self.feature_select = nn.Sequential(
            nn.Linear(inner_dim * 2, inner_dim),
            nn.GELU(),
            nn.Linear(inner_dim, inner_dim)
        )


        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, out_channels)
        )


        self.norm = nn.LayerNorm(inner_dim)

    def forward(self, student_feature):
        B, N, C = student_feature.shape


        qkv = self.to_qkv(student_feature).chunk(3, dim=-1)
        q, k, v = map(lambda t: t.reshape(B, N, self.heads, -1).transpose(1, 2), qkv)


        k = k.softmax(dim=-1)
        context = torch.einsum('bhnd,bhne->bhde', k, v)
        out = torch.einsum('bhnd,bhde->bhne', q, context)
        out = out.transpose(1, 2).reshape(B, N, -1)


        gate_value = self.gate(out)
        out = out * gate_value


        context_feat = self.context_proj(context.reshape(B, self.heads, -1)).reshape(B, self.heads, -1)
        context_feat = context_feat.unsqueeze(2).expand(-1, -1, N, -1).reshape(B, N, -1)


        combined = torch.cat([out, context_feat], dim=-1)
        out = self.feature_select(combined)
        out = self.norm(out + out)


        out = self.to_out(out)

        return out

class AttentionFusion(nn.Module):
    

    def __init__(self, in_channels, out_channels, spatial_channel_attn=False):
        super().__init__()
        self.spatial_channel_attn = spatial_channel_attn

        if spatial_channel_attn:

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


        self.spatial_attention = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 8, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 8, 1, kernel_size=1),
            nn.Sigmoid()
        )


        self.reduce_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        ca_weight = self.channel_attention(x)
        x_ca = x * ca_weight


        sa_weight = self.spatial_attention(x_ca)
        x_sa = x_ca * sa_weight


        out = self.reduce_conv(x_sa)
        return out

class LayerwiseFusion(nn.Module):
    

    def __init__(self, in_dim, embed_dim, num_heads=8, drop=0.0):
        super().__init__()
        import torch.nn as nn_

        self.layer_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_dim, embed_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(embed_dim),
                nn.ReLU(inplace=True)
            ) for _ in range(4)
        ])

        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads,
                                                dropout=drop, batch_first=True)
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)

        self.layer_gate = nn.Parameter(torch.ones(4) / 4)

    def forward(self, feat_maps):

        B, _, H, W = feat_maps[0].shape
        proj = [proj_fm(fm) for proj_fm, fm in zip(self.layer_projs, feat_maps)]

        gate = torch.softmax(self.layer_gate, dim=0) * len(proj)
        fused_sum = sum(g * p for g, p in zip(gate, proj))

        q = proj[-1].flatten(2).permute(0, 2, 1)
        kv = torch.stack([p.flatten(2).permute(0, 2, 1) for p in proj], dim=1)
        kv = kv.reshape(B, 4 * H * W, -1)
        attn_out, _ = self.cross_attn(self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv))
        attn_out = attn_out.permute(0, 2, 1).reshape(B, -1, H, W)
        out = fused_sum + attn_out
        return out



class MomentumQueue:
    

    def __init__(self, queue_size=16384, feature_dim=256, temp=0.07, momentum=0.999):
        
        self.queue_size = queue_size
        self.feature_dim = feature_dim
        self.temp = temp
        self.momentum = momentum


        self.queue = torch.randn(queue_size, feature_dim)
        self.queue = F.normalize(self.queue, dim=-1)


        self.ptr = 0

    @torch.no_grad()
    def update(self, features):
        

        if features.dim() == 3:
            B, N, D = features.shape
            features = features.reshape(-1, D)


        if features.shape[-1] != self.feature_dim:
            raise ValueError(f"Feature dimension {features.shape[-1]} doesn't match queue dimension {self.feature_dim}")

        features = F.normalize(features, dim=-1)


        num_features = features.shape[0]
        for i in range(num_features):

            self.queue[self.ptr] =(1-self.momentum) * features[i].cpu()+self.queue[self.ptr] * self.momentum
            self.ptr = (self.ptr + 1) % self.queue_size

    def contrastive_loss(self, student_features, positive_features=None, return_logits=False):
        

        if student_features.dim() == 3:
            B, N, D = student_features.shape
            student_flat = student_features.reshape(-1, D)
        else:
            student_flat = student_features
            B, N = 1, len(student_features)


        if student_flat.shape[-1] != self.feature_dim:
            raise ValueError(
                f"Student feature dimension {student_flat.shape[-1]} doesn't match queue dimension {self.feature_dim}")


        student_norm = F.normalize(student_flat, dim=-1)
        queue_norm = self.queue.to(student_norm.device)


        if positive_features is not None:
            if positive_features.dim() == 3:
                B, N, D = positive_features.shape
                pos_flat = positive_features.reshape(-1, D)
            else:
                pos_flat = positive_features

            if pos_flat.shape[-1] != self.feature_dim:
                raise ValueError(
                    f"Positive feature dimension {pos_flat.shape[-1]} doesn't match queue dimension {self.feature_dim}")

            pos_norm = F.normalize(pos_flat, dim=-1)

            pos_sim = (student_norm * pos_norm).sum(dim=-1) / self.temp
        else:

            sim_matrix = student_norm @ queue_norm.T
            pos_sim, pos_idx = sim_matrix.max(dim=-1)
            pos_sim = pos_sim / self.temp


        neg_sim = student_norm @ queue_norm.T / self.temp


        logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)


        labels = torch.zeros(len(student_flat), dtype=torch.long, device=student_norm.device)


        loss = F.cross_entropy(logits, labels)

        if return_logits:
            return loss, logits
        return loss

    def to(self, device):
        
        self.queue = self.queue.to(device)
        return self

class CosineDistillLoss(nn.Module):
    
    def __init__(self, temperature=0.1, use_mse_fallback=False):
        super().__init__()
        self.temperature = temperature
        self.use_mse_fallback = use_mse_fallback
        
    def forward(self, student_features, teacher_features):
        

        student_norm = F.normalize(student_features, dim=-1)
        teacher_norm = F.normalize(teacher_features, dim=-1)
        

        cos_sim = (student_norm * teacher_norm).sum(dim=-1)
        

        loss = (1 - cos_sim).mean()
        

        if self.use_mse_fallback:
            mse_loss = F.mse_loss(student_features, teacher_features)
            loss = 0.7 * loss + 0.3 * mse_loss
            
        return loss

class HybridDistillLoss(nn.Module):
    
    def __init__(self, alpha=0.5, normalize_mse=False, mode='hybrid'):
        super().__init__()
        self.alpha = alpha
        self.normalize_mse = normalize_mse
        self.mode = mode
        
    def forward(self, student_features, teacher_features):

        student_norm = F.normalize(student_features, dim=-1)
        teacher_norm = F.normalize(teacher_features, dim=-1)
        cos_sim = (student_norm * teacher_norm).sum(dim=-1)
        loss_cosine = (1 - cos_sim).mean()
        



        loss_mse = F.mse_loss(student_features, teacher_features)
        if self.normalize_mse:
            scale = teacher_features.pow(2).mean().detach().clamp(min=1e-6)
            loss_mse = loss_mse / scale


        if self.mode == 'mse':
            loss = loss_mse
        elif self.mode == 'cos':
            loss = loss_cosine
        else:
            loss = self.alpha * loss_cosine + (1 - self.alpha) * loss_mse
        return loss


class DPT(nn.Module):

    def __init__(
            self,
            encoder_size='small',
            nclass=21,
            features=128,
            out_channels=[96, 192, 384, 768],
            use_bn=False,
            size=518,
            hidden_layer_dim_for_translator=1024,

            use_momentum_queue=True,
            queue_size=16384,
            contrastive_temp=0.07,
            distill_loss_type='hybrid',
            hybrid_alpha=0.5,
            use_contrastive=True,
            contrastive_weight=0.5,
            use_clip_expert=True,
            use_mf=True,
            use_gat=True,
            mf_layer_weights=False,
            gat_layernorm=False,
            gat_residual=False,
            td2_normalize=False,
            mf_spatial_attn=False,
            mf_residual=False,
            mf_layerwise=False,
            td2_mode='hybrid',
            gat_single_branch=False,
            gat_use_mlp=True,
            gat_use_conv=True,
            gat_fixed_gate=None,
            distill_only_clip=False,
            random_teacher_feature=False,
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

        self.backbone = DINOv2(model_name=encoder_size)

        self.embed_dim = self.backbone.embed_dim


        self.head = DPTHead(nclass, self.embed_dim, features, use_bn, out_channels=out_channels)
        self.encoder_size = encoder_size
        self.backbone = DINOv2(model_name=encoder_size)
        self.embed_dim = self.backbone.embed_dim
        self.head = DPTHead(nclass, self.backbone.embed_dim, features, use_bn, out_channels=out_channels)


        self.Dino_teacher_model = DINOv2(model_name='small')
        state_dict = torch.load('./pretrained/dinov2_small.pth')
        self.Dino_teacher_model.load_state_dict(state_dict)
        self.Dino_teacher_dim = self.Dino_teacher_model.embed_dim


        if use_clip_expert:
            self.clip_model, _ = load_clip("ViT-L/14", device="cuda")
        else:
            self.clip_model = None


        for param in self.Dino_teacher_model.parameters():
            param.requires_grad = False
        if self.clip_model is not None:
            for param in self.clip_model.parameters():
                param.requires_grad = False

        self.patch_num = size // 14

















        if self.use_gat:
            if self.gat_single_branch:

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

            self.feature_translator_for_dino = feature_translator(
                self.embed_dim, self.Dino_teacher_dim, hidden_layer_dim_for_translator
            )
        self.feature_translator_for_clip = (
            CrossModalAdaptiveTranslator(self.embed_dim, 1024, hidden_layer_dim_for_translator,
                                         use_layernorm=self.gat_layernorm,
                                         use_residual=self.gat_residual)
            if use_clip_expert else None
        )


        self.project_dino = nn.Linear(self.Dino_teacher_dim, self.embed_dim)
        self.project_clip = nn.Linear(1024, self.embed_dim) if use_clip_expert else None


        self.use_momentum_queue = use_momentum_queue
        self.use_contrastive = use_contrastive
        self.contrastive_weight = contrastive_weight


        self.contrastive_feature_dim = 256


        self.expert_feature_dim = self.Dino_teacher_dim + (1024 if use_clip_expert else 0)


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

            self.distill_loss_fn = nn.MSELoss()


        if use_momentum_queue:
            self.momentum_queue = MomentumQueue(
                queue_size=queue_size,
                feature_dim=self.contrastive_feature_dim,
                temp=contrastive_temp
            )


        self.contrastive_proj = nn.Sequential(
            nn.Linear(self.expert_feature_dim, self.expert_feature_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.expert_feature_dim // 2, self.contrastive_feature_dim),
            nn.ReLU(),
            nn.Linear(self.contrastive_feature_dim, self.contrastive_feature_dim)
        )

        self.fusion_conv = nn.Sequential(
            nn.Conv2d(self.embed_dim * 4, self.embed_dim, kernel_size=1),
            nn.BatchNorm2d(self.embed_dim),
            nn.ReLU(inplace=True)
        )


        if self.use_mf:
            if self.mf_layerwise:

                self.fusion_conv = LayerwiseFusion(self.embed_dim, self.embed_dim)
                self.mf_layer_scale = None
            else:
                self.fusion_conv = AttentionFusion(self.embed_dim * 4, self.embed_dim,
                                                   spatial_channel_attn=self.mf_spatial_attn)
            if self.mf_layer_weights and not self.mf_layerwise:

                self.mf_layer_scale = nn.Parameter(torch.ones(4))
        else:
            self.fusion_conv = None

    def lock_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def _compute_loss_dino_only(self, x, student_dino_feature, out):
        
        with torch.no_grad():
            if self.random_teacher_feature:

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


    def get_expert_features(self, x, x_clip):
        
        with torch.no_grad():
            dino_features = self.Dino_teacher_model.get_intermediate_layers(
                x, self.intermediate_layer_idx['small']
            )
            dino_feature = dino_features[-1]



            clip_output = self.clip_model.encode_image(x_clip)

            clip_feature = clip_output


            if isinstance(clip_output, (tuple, list)):
                clip_output = clip_output[0]


            if clip_output.dim() == 4:

                clip_features = clip_output.mean(dim=[2, 3])
            elif clip_output.dim() == 3:

                clip_features = clip_output.mean(dim=1)
            elif clip_output.dim() == 2:

                clip_features = clip_output
            else:
                raise ValueError(f"Unexpected clip_output dimension: {clip_output.shape}")


            clip_features = clip_features.float()


            B, N, _ = dino_feature.shape
            clip_feature_expanded = clip_features.unsqueeze(1).expand(B, N, -1)


        expert_features = torch.cat([dino_feature, clip_feature_expanded], dim=-1)
        return expert_features, dino_feature, clip_feature


    def get_student_expert_features(self, student_dino_feature, student_clip_feature):
        

        if student_dino_feature.shape[1] != student_clip_feature.shape[1]:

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



    def forward(self, x, compute_loss=False):
        patch_h, patch_w = x.shape[-2] // 14, x.shape[-1] // 14


        features = self.backbone.get_intermediate_layers(
            x, self.intermediate_layer_idx[self.encoder_size]
        )

        B = x.shape[0]
        if self.use_mf:

            feat_maps = []
            _scales = None
            if getattr(self, 'mf_layer_weights', False) and hasattr(self, 'mf_layer_scale'):
                _scales = torch.softmax(self.mf_layer_scale, dim=0) * len(features)
            for _i, feat in enumerate(features):
                n = feat.shape[1]
                h = w = int(n ** 0.5)
                feat_map = feat.permute(0, 2, 1).reshape(B, -1, h, w)
                if _scales is not None:
                    feat_map = feat_map * _scales[_i]
                feat_maps.append(feat_map)
            if self.mf_layerwise:
                fused_feat = self.fusion_conv(feat_maps)
            else:
                concat_feat = torch.cat(feat_maps, dim=1)
                fused_feat = self.fusion_conv(concat_feat)
            student_feature = fused_feat.flatten(2).permute(0, 2, 1)
            if self.mf_residual:

                student_feature = student_feature + features[-1]
        else:

            student_feature = features[-1]



        student_dino_feature = self.feature_translator_for_dino(student_feature)

        if self.use_clip_expert:

            x_clip = F.interpolate(x, (224, 224), mode='bilinear', align_corners=True)


            student_clip_feature_raw = self.backbone.get_intermediate_layers(
                x_clip, self.intermediate_layer_idx[self.encoder_size]
            )[-1]


            student_clip_feature = self.feature_translator_for_clip(student_clip_feature_raw)
        else:
            x_clip = None
            student_clip_feature = None




        B = x.shape[0]


        student_n = student_feature.shape[1]
        target_h = int(student_n ** 0.5)
        target_w = target_h


        if self.use_clip_expert:
            clip_n = student_clip_feature.shape[1]
            clip_h = int(clip_n ** 0.5)
            clip_w = clip_h
        else:
            clip_h = clip_w = None



        if self.use_clip_expert:
            student_clip_map = student_clip_feature.permute(0, 2, 1).reshape(B, 1024, clip_h, clip_w)


            student_clip_map_resized = F.interpolate(
                student_clip_map,
                size=(target_h, target_w),
                mode='bilinear',
                align_corners=True
            )


            student_clip_aligned = student_clip_map_resized.reshape(B, 1024, -1).permute(0, 2, 1)
            student_clip_aligned = self.project_clip(student_clip_aligned)
        else:
            student_clip_aligned = None


        student_dino_feature_aligned = self.project_dino(student_dino_feature)


        if self.use_clip_expert:
            fused_feature = 0.8 * student_feature + 0.1 * (student_dino_feature_aligned + student_clip_aligned)
        else:
            fused_feature = 0.8 * student_feature + 0.2 * student_dino_feature_aligned
        features = list(features)
        features[-1] = fused_feature
        features = tuple(features)


        out = self.head(features, patch_h, patch_w)
        out = F.interpolate(out, (patch_h * 14, patch_w * 14), mode='bilinear', align_corners=True)

        if compute_loss:
            if not self.use_clip_expert:
                return self._compute_loss_dino_only(x, student_dino_feature, out)


            expert_features, dino_feature, clip_feature = self.get_expert_features(x, x_clip)


            student_clip_map_for_loss = student_clip_feature.permute(0, 2, 1).reshape(B, 1024, clip_h, clip_w)
            student_clip_map_resized_for_loss = F.interpolate(
                student_clip_map_for_loss,
                size=(target_h, target_w),
                mode='bilinear',
                align_corners=True
            )
            student_clip_aligned_for_loss = student_clip_map_resized_for_loss.reshape(B, 1024, -1).permute(0, 2,
                                                                                                           1)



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


            student_expert_features = self.get_student_expert_features(
                student_dino_feature,
                student_clip_aligned_for_loss
            )





            loss_dino = self.distill_loss_fn(student_dino_feature, dino_feature)
            loss_clip = self.distill_loss_fn(student_clip_aligned_for_loss, clip_feature_aligned)
            if self.distill_only_clip:

                distill_loss = loss_clip
            else:
                distill_loss = (loss_dino + loss_clip) / 2


            contrastive_loss = torch.tensor(0.0, device=x.device)

            if self.use_contrastive and self.use_momentum_queue:

                student_expert_proj = self.contrastive_proj(student_expert_features)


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


                contrastive_loss = self.momentum_queue.contrastive_loss(
                    student_expert_proj,
                    positive_features=expert_proj
                )


                with torch.no_grad():
                    expert_features_to_store = self.contrastive_proj(expert_aligned)
                    self.momentum_queue.update(expert_features_to_store)


            if self.use_contrastive:
                total_loss = distill_loss + self.contrastive_weight * contrastive_loss

            else:
                total_loss = distill_loss

            return out, distill_loss, contrastive_loss

        return out


