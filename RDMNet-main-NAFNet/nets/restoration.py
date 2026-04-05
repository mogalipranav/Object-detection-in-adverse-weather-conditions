import torch
from torch import nn
import torch.nn as nn
import torch.nn.functional as F



class DownSample(nn.Module):
    def __init__(self, in_channels, s_factor):
        super(DownSample, self).__init__()
        self.down = nn.Sequential(nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=False),
                                  nn.Conv2d(in_channels, in_channels * s_factor, 1, stride=1, padding=0))

    def forward(self, x):
        x = self.down(x)
        return x


class UpSample(nn.Module):
    def __init__(self, in_channels, s_factor):
        super(UpSample, self).__init__()
        self.up = nn.Sequential(nn.Upsample(scale_factor=s_factor, mode='bilinear', align_corners=False),
                                nn.Conv2d(in_channels, in_channels // 2, 1, stride=1, padding=0))

    def forward(self, x):
        x = self.up(x)
        return x


class Focus(nn.Module):
    def __init__(self, in_channels, n_feats, ksize=1, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels * 4, n_feats, ksize, stride, padding=ksize // 2)

    def forward(self, x):
        patch_top_left = x[..., ::2, ::2]
        patch_bot_left = x[..., 1::2, ::2]
        patch_top_right = x[..., ::2, 1::2]
        patch_bot_right = x[..., 1::2, 1::2]
        x = torch.cat((patch_top_left, patch_bot_left, patch_top_right, patch_bot_right,), dim=1, )
        return self.conv(x)


class ChannelAttention(nn.Module):
    def __init__(self, n_feats, reduction, relu=True):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.ca = nn.Sequential(
            nn.Conv2d(n_feats, n_feats // reduction, kernel_size=1),
            nn.ReLU(inplace=True) if relu else nn.SiLU(True),
            nn.Conv2d(n_feats // reduction, n_feats, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.ca(self.avg_pool(x))
        return x * y


# class CAB(nn.Module):
#    def __init__(self, n_feats, reduction, relu=True):
#        super().__init__()
#        self.conv_1 = nn.Conv2d(n_feats, n_feats // reduction, kernel_size=3, padding=1)
#        self.act = nn.ReLU(inplace=True) if relu else nn.SiLU(inplace=True)
#        self.conv_2 = nn.Conv2d(n_feats // reduction, n_feats, kernel_size=3, padding=1)
#        self.ca = ChannelAttention(n_feats, reduction, relu=relu)

#    def forward(self, x):
#        x = self.conv_2(self.act(self.conv_1(x)))
#        x = self.ca(x)
#        return x





# SimpleGate definition (assuming you have this, but provided for completeness)
class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2



# NAFNet uses a custom LayerNorm that operates on 2D images (Channel-First)
class LayerNorm2d(nn.Module):
    def __init__(self, channels):
        super(LayerNorm2d, self).__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        # Calculate mean and variance across the channel dimension
        mu = x.mean(dim=1, keepdim=True)
        sigma = x.var(dim=1, unbiased=False, keepdim=True)
        # Normalize and apply affine transformation
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias



class CAB(nn.Module):
    """
    Upgraded to NAFBlock architecture (SOTA for Image Restoration).
    """
    def __init__(self, n_feat, reduction=8, relu=True):
        super(CAB, self).__init__()
        # Note: reduction and relu args are kept for compatibility with RDMNet's 
        # original instantiation, but are not used in the NAFNet architecture.
        
        dw_channel = n_feat * 2
        
        # Reverted to LayerNorm2d. NAFNet relies on LayerNorm for stability.
        self.norm1 = LayerNorm2d(n_feat)
        self.conv1 = nn.Conv2d(n_feat, dw_channel, 1)
        self.conv2 = nn.Conv2d(dw_channel, dw_channel, 3, padding=1, groups=dw_channel)
        self.sg = SimpleGate()
        
        # Simplified Channel Attention (SCA)
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channel // 2, dw_channel // 2, 1)
        )
        self.conv3 = nn.Conv2d(dw_channel // 2, n_feat, 1)
        
        self.norm2 = LayerNorm2d(n_feat)
        ffn_channel = 2 * n_feat
        self.conv4 = nn.Conv2d(n_feat, ffn_channel, 1)
        self.conv5 = nn.Conv2d(ffn_channel // 2, n_feat, 1)

        # Added SkipInit parameters for training stability
        self.beta = nn.Parameter(torch.zeros((1, n_feat, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, n_feat, 1, 1)), requires_grad=True)

    def forward(self, inp):
        # Spatial and Channel Mixing
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        
        # Apply SkipInit to the first residual connection
        y = inp + x * self.beta
        
        # Feed Forward Network
        x = self.norm2(y)
        x = self.conv4(x)
        x = self.sg(x)
        x = self.conv5(x)
        
        # Apply SkipInit to the second residual connection
        return y + x * self.gamma

class Encoder(nn.Module):
    def __init__(self, in_channels=3, n_feats=32, reduction=8, relu=True):
        super().__init__()
        self.num_blocks = [1, 1, 1, 1, 1]
        # 640x640
        self.emb_in = Focus(in_channels, n_feats, ksize=3, stride=1)
        # 320x320
        self.e1 = nn.Sequential(*[CAB(n_feats, reduction, relu=relu) for _ in range(self.num_blocks[0])])
        self.down2 = DownSample(n_feats, s_factor=2)
        # 160x160
        self.e2 = nn.Sequential(*[CAB(n_feats * 2, reduction, relu=relu) for _ in range(self.num_blocks[1])])
        self.down3 = DownSample(n_feats * 2, s_factor=2)
        # 80x80
        self.e3 = nn.Sequential(*[CAB(n_feats * 4, reduction, relu=relu) for _ in range(self.num_blocks[2])])
        self.down4 = DownSample(n_feats * 4, s_factor=2)
        # 40x40
        self.e4 = nn.Sequential(*[CAB(n_feats * 8, reduction, relu=relu) for _ in range(self.num_blocks[3])])
        self.down5 = DownSample(n_feats * 8, s_factor=2)
        # 20x20
        self.e5 = nn.Sequential(*[CAB(n_feats * 16, reduction, relu=relu) for _ in range(self.num_blocks[4])])

        self.att1 = nn.Sequential(*[nn.Conv2d(n_feats, n_feats, kernel_size=1), nn.Sigmoid()])
        self.att2 = nn.Sequential(*[nn.Conv2d(n_feats * 2, n_feats * 2, kernel_size=1), nn.Sigmoid()])
        self.att3 = nn.Sequential(*[nn.Conv2d(n_feats * 4, n_feats * 4, kernel_size=1), nn.Sigmoid()])
        self.att4 = nn.Sequential(*[nn.Conv2d(n_feats * 8, n_feats * 8, kernel_size=1), nn.Sigmoid()])
        self.att5 = nn.Sequential(*[nn.Conv2d(n_feats * 16, n_feats * 16, kernel_size=1), nn.Sigmoid()])

    def forward(self, x, inter):
        # 640x640x32
        emb = self.emb_in(x)
        # 320x320x64
        e1 = self.e1(self.att1(emb + inter[0]) * emb)
        down2 = self.down2(e1)
        # 160x160x128
        e2 = self.e2(self.att2(down2 + inter[1]) * down2)
        down3 = self.down3(e2)
        # 80x80x256
        e3 = self.e3(self.att3(down3 + inter[2]) * down3)
        down4 = self.down4(e3)
        # 40x40x512
        e4 = self.e4(self.att4(down4 + inter[3]) * down4)
        down5 = self.down5(e4)
        # 20x20x1024
        e5 = self.e5(self.att5(down5 + inter[4]) * down5)

        return e1, e2, e3, e4, e5


class Decoder(nn.Module):
    def __init__(self, out_channel=3, n_feats=32, reduction=8, relu=True):
        super().__init__()
        self.num_blocks = [1, 1]
        # 80x80x256
        self.up3 = UpSample(n_feats * 4, s_factor=2)
        # 160x160x128
        self.d2 = nn.Sequential(*[CAB(n_feats * 2, reduction, relu=relu) for _ in range(self.num_blocks[0])])
        self.up2 = UpSample(n_feats * 2, s_factor=2)
        # 320x320x64
        self.d1 = nn.Sequential(*[CAB(n_feats * 1, reduction, relu=relu) for _ in range(self.num_blocks[1])])
        self.up1 = UpSample(n_feats * 1, s_factor=2)
        # 640x640x32
        self.emb_out = nn.Sequential(
            CAB(n_feats // 2, reduction, relu=relu),
            nn.Conv2d(n_feats // 2, out_channel, kernel_size=3, padding=1),
        )

    def forward(self, x, e, img):
        # x 为多尺度特征融合后的最后一个尺度的特征
        up3 = self.up3(x)
        d2 = self.d2(up3 + e[1])
        up2 = self.up2(d2)
        d1 = self.d1(up2 + e[0])
        up1 = self.up1(d1)
        out = self.emb_out(up1)
        return out + img



