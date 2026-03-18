"""
YOLOv8-Pose Decoupled Head
分类、回归、关键点三分支解耦
"""

import torch
import torch.nn as nn


class DecoupledHead(nn.Module):
    """
    解耦头: 分类分支、回归分支、关键点分支
    Anchor-free方式，直接预测相对于网格中心的偏移
    """

    def __init__(
        self,
        in_channels=[256, 512, 1024],
        num_classes=80,
        num_keypoints=17,
        reg_max=16,
        stride=[8, 16, 32],
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_keypoints = num_keypoints
        self.reg_max = reg_max
        self.stride = stride
        self.num_outputs = num_classes + num_keypoints * 3 + 4

        c2 = max((16, in_channels[0] // 4, reg_max * 4))
        c3 = max(in_channels[0], min(self.num_classes, 100))

        self.cv2 = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(
                    nn.Conv2d(in_ch, c2, 3, 1, 1, bias=False),
                    nn.BatchNorm2d(c2),
                    nn.SiLU(inplace=True),
                ),
                nn.Sequential(
                    nn.Conv2d(c2, c2, 3, 1, 1, bias=False),
                    nn.BatchNorm2d(c2),
                    nn.SiLU(inplace=True),
                ),
                nn.Conv2d(c2, 4 * reg_max, 1),
            )
            for in_ch in in_channels
        )

        self.cv3 = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(
                    nn.Conv2d(in_ch, c3, 3, 1, 1, bias=False),
                    nn.BatchNorm2d(c3),
                    nn.SiLU(inplace=True),
                ),
                nn.Sequential(
                    nn.Conv2d(c3, c3, 3, 1, 1, bias=False),
                    nn.BatchNorm2d(c3),
                    nn.SiLU(inplace=True),
                ),
                nn.Conv2d(c3, num_classes, 1),
            )
            for in_ch in in_channels
        )

        self.cv4 = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(
                    nn.Conv2d(in_ch, c2, 3, 1, 1, bias=False),
                    nn.BatchNorm2d(c2),
                    nn.SiLU(inplace=True),
                ),
                nn.Sequential(
                    nn.Conv2d(c2, c2, 3, 1, 1, bias=False),
                    nn.BatchNorm2d(c2),
                    nn.SiLU(inplace=True),
                ),
                nn.Conv2d(c2, num_keypoints * 3, 1),
            )
            for in_ch in in_channels
        )

        self.dfl = DFL(reg_max)

    def forward(self, features):
        outputs = []
        for i, feat in enumerate(features):
            box = self.cv2[i](feat)
            cls = self.cv3[i](feat)
            kpt = self.cv4[i](feat)
            outputs.append(torch.cat([box, cls, kpt], 1))
        return outputs

    def decode_boxes(self, outputs, anchors):
        """解码边界框"""
        grids = []
        bboxes = []

        for i, output in enumerate(outputs):
            bs, _, h, w = output.shape
            stride = self.stride[i]

            grid = self._make_grid(w, h, stride, output.device)
            grids.append(grid)

            box = output[:, : self.reg_max * 4, :, :]
            box = self.dfl(box)
            box = box.view(bs, 4, self.reg_max, -1).permute(0, 2, 1, 0)
            box = box.reshape(bs, -1, 4)

            xy = (grid[:, :2] + box[:, :, :2]) * stride
            wh = box[:, :, 2:4]
            bboxes.append(torch.cat([xy, wh], dim=-1))

        return torch.cat(bboxes, dim=1)

    def _make_grid(self, w, h, stride, device):
        yv, xv = torch.meshgrid([torch.arange(h, device=device), torch.arange(w, device=device)], indexing='ij')
        grid = torch.stack((xv, yv), 2).float()
        grid = grid.repeat(1, 1, 1, 2) * stride
        return grid


class DFL(nn.Module):
    """Distribution Focal Loss"""

    def __init__(self, c1=16):
        super().__init__()
        self.c1 = c1
        self.register_buffer('project', torch.arange(c1, dtype=torch.float))

    def forward(self, x):
        b, c, h, w = x.shape
        x = x.view(b, 4, self.c1, -1).permute(0, 2, 1, 3).softmax(dim=1)
        x = torch.matmul(x, self.project.repeat(1, 2).view(1, -1, 1, 1).squeeze(0))
        return x.view(b, 4, h, w)


def build_yolov8_head(num_classes=80, num_keypoints=17, in_channels=[256, 512, 1024]):
    """构建YOLOv8-Pose头"""
    return DecoupledHead(
        in_channels=in_channels,
        num_classes=num_classes,
        num_keypoints=num_keypoints,
        reg_max=16,
        stride=[8, 16, 32],
    )
