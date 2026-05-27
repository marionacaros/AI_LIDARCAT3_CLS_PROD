import torch.nn as nn
import torch.nn.functional as F
from src.models.pointnet2_utils import PointNetSetAbstraction, PointNetFeaturePropagation
import torch

EMBED_DIM = 512 


class PointNetAbstractionEncoder(nn.Module):
    """
    All features defining each point (x,y,z,HAG,I,G,B,NDVI) + coordinate z after FPS are used in each setabstraction network
    """
    def __init__(self, is_barlow=False, group_all=False, num_feat=5):
        super(PointNetAbstractionEncoder, self).__init__()
        self.num_feat = num_feat
        self.return_gl_embed = is_barlow
        self.sa1 = PointNetSetAbstraction(npoint=1024, radius=0.1, nsample=32, in_channel= num_feat + 3, mlp=[32, 32, 64],
                                          group_all=False)
        self.sa2 = PointNetSetAbstraction(256, 0.2, 32, 64 + 3, [64, 64, 128], False)  
        self.sa3 = PointNetSetAbstraction(64, 0.4, 32, 128 + 3, [128, 128, 256], False)
        self.sa4 = PointNetSetAbstraction(16, 0.8, 32, 256 + 3, [256, 256, EMBED_DIM], group_all)

    def forward(self, pc):
        l0_points = pc
        l0_xyz = pc[:, :3, :]

        l1_xyz, l1_points = self.sa1(l0_xyz, l0_points)  # [b, 3, 1024] [b, 64, 1024]
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)  # [b, 3 ,256] [b, 128, 256]
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)  # [b, 3, 64] [b, 526, 64]
        l4_xyz, l4_points = self.sa4(l3_xyz, l3_points)  # [b, 3, 16] [b, 512, 16]

        if self.return_gl_embed:
            l4_points = l4_points.view(-1, EMBED_DIM)
            return l4_points

        else:
            return l1_xyz, l1_points, l2_xyz, l2_points, l3_xyz, l3_points, l4_xyz, l4_points


class PointNet2GlobalViews(nn.Module):

    def __init__(self, num_classes, num_feat=5, infer=False):
        super(PointNet2GlobalViews, self).__init__()

        self.encoder = PointNetAbstractionEncoder(num_feat=num_feat)
        self.view_embed_dim = 128
        self.cnnviews = CNN(self.view_embed_dim)

        self.fp4 = PointNetFeaturePropagation(768 + 3*self.view_embed_dim, [256, 256])  # 768 channels + 192
        self.fp3 = PointNetFeaturePropagation(384, [256, 256])
        self.fp2 = PointNetFeaturePropagation(320, [256, 128])
        self.fp1 = PointNetFeaturePropagation(128, [128, 128, 128])
        self.conv1 = nn.Conv1d(128, 128, 1)
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.5)
        self.classifier = nn.Conv1d(128, num_classes, 1)
        self.infer = infer

    def forward(self, pc, views, mapping=None):
        '''
        pc [B, D, N]
        views  [batch, 3, img_size, img_size]
        '''
        # init tensor for view embeddings
        view_embeds = torch.Tensor().to(pc.device)
        
        # Get embeding with CNN from each view 
        for v in range(views.shape[1]):
            view = views[:,v:v+1,:,:]
            emb = self.cnnviews(view)  
            # Concatenate along the feature dimension
            view_embeds = torch.cat((view_embeds, emb), dim=1)  # [B, num_views * embedding_dim]

        l0_xyz = pc[:, :3, :]
        
        # TODO: provar concatenar embeddings al inici

        l1_xyz, l1_points, l2_xyz, l2_points, l3_xyz, l3_points, l4_xyz, l4_points = self.encoder(pc)

        l4_points = l4_points.view(-1, EMBED_DIM, 16) # [B, 512, 16]
        
        # repeat tensor
        if not self.infer:
            # train
            view_embeds = view_embeds.unsqueeze(-1).expand(-1, -1, 16) # [1, 192, 16]
        else:
            view_embeds = view_embeds.unsqueeze(-1).expand(l4_points.shape[0], -1, 16) # [B, 192, 16]

        # TODO: concatenar embeddings 
        l4_points = torch.cat((l4_points, view_embeds),dim=1)

        l3_points = self.fp4(l3_xyz, l4_xyz, l3_points, l4_points)  # [b, 256, 64]
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)  # [b, 256, 256]
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)  # [b, 128, 1024]
        l0_points = self.fp1(l0_xyz, l1_xyz, None, l1_points)  # [b, 128, 4096]

        x = self.drop1(F.relu(self.bn1(self.conv1(l0_points))))  # [b, 128, 4096]
        x = self.classifier(x)  # [b, n_classes, 4096]
        x = F.log_softmax(x, dim=1)  # [b, n_classes, 4096]
        x = x.permute(0, 2, 1)
        # l4 -> transf feature # changed l4_points for None
        return x, None
        


class get_loss(nn.Module):
    def __init__(self):
        super(get_loss, self).__init__()

    def forward(self, pred, target, trans_feat, weight):
        total_loss = F.nll_loss(pred, target, weight=weight)

        return total_loss


class CNN(nn.Module):
    def __init__(self, embedding_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride = 2, padding=1),     # Assuming grayscale image
            nn.ReLU(),
            nn.MaxPool2d(2),                                # [B, 16, H/2, W/2]

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                                # [B, 32, H/4, W/4]

            nn.Conv2d(32, 32, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(2),                                # [B, 64, H/8, W/8]
        )
        self.fc = nn.Linear(32*14*14, embedding_dim)

    def forward(self, x):
        x = self.encoder(x) # [batch, 32, 14, 14]
        x = x.view(x.size(0), -1)
        return self.fc(x)
    

class PointNet2LocalViews(nn.Module):

    def __init__(self, num_classes):
        super(PointNet2LocalViews, self).__init__()

        self.encoder = PointNetAbstractionEncoder(num_feat=64+8)
        self.unet = UNetSmall(n_channels=1, n_classes=num_classes)
        self.view_fuser = MLP(input_dim=192, hidden_dim=128, output_dim=64)

        self.fp4 = PointNetFeaturePropagation(768, [256, 256])  # 768 channels + 96
        self.fp3 = PointNetFeaturePropagation(384, [256, 256])
        self.fp2 = PointNetFeaturePropagation(320, [256, 128])
        self.fp1 = PointNetFeaturePropagation(128, [128, 128, 128])
        self.conv1 = nn.Conv1d(128, 128, 1)
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.5)
        self.classifier = nn.Conv1d(128, num_classes, 1)

    def forward(self, pc, views, point2pix=None):
        '''
        pc [B, D, N]  
        views  [B, 3, img_size, img_size]
        point2pix [B, 3, N, 3] → for each view: [point_id, x, y]
        N-> num sampled points
        '''
        B, D, N = pc.shape
        _, V, H, W = views.shape
        device = pc.device
        all_feats=[]
       # Init 2D image features with UNet from each view 
        feat_views = torch.Tensor().to(device)

        # in training a loop is needed to process each view for the whole batch. in inference the batch dimension could be the 3 views. 
        for v in range(views.shape[1]):
            view = views[:,v:v+1,:,:] # [B, 1, H, W]
            # apply UNet
            feat_2d = self.unet(view)  # [B, C=64, 256, 256]

            # Extract pixel coordinates for all batches and points
            x = point2pix[:, v, :, 1].long() #.clamp(0, W - 1)  # [B, N]
            y = point2pix[:, v, :, 2].long() #.clamp(0, H - 1)  # [B, N]

            # Build batch index for advanced indexing
            batch_idx = torch.arange(B, device=device).view(B, 1).expand(B, N)  # [B, N]

            # Gather 2D features for each point in the view
            feat_points = feat_2d[batch_idx, :, y, x]  # [B, 4096, C=64]
            feat_points = feat_points.transpose(1, 2)  # [B, C, N]

            # Concatenate 2D features to input point cloud features
            # pc = torch.cat((pc, feat_points), dim=1)  # [B, D + 3*C, N]
            feat_views = torch.cat((feat_views, feat_points), dim=1)  # [B, D + 3*C, N]

        # MLP
        fused_feats = self.view_fuser(feat_views)           # [B, 64, N]
        pc = torch.cat((pc, fused_feats), dim=1)             # [B, D + 64, N]

        # pc shape [B, 200, N]
        l0_xyz = pc[:, :3, :]
        
        l1_xyz, l1_points, l2_xyz, l2_points, l3_xyz, l3_points, l4_xyz, l4_points = self.encoder(pc)

        l4_points = l4_points.view(-1, EMBED_DIM, 16)

        l3_points = self.fp4(l3_xyz, l4_xyz, l3_points, l4_points)  # [b, 256, 64]
        l2_points = self.fp3(l2_xyz, l3_xyz, l2_points, l3_points)  # [b, 256, 256]
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)  # [b, 128, 1024]
        l0_points = self.fp1(l0_xyz, l1_xyz, None, l1_points)  # [b, 128, 4096]

        x = self.drop1(F.relu(self.bn1(self.conv1(l0_points))))  # [b, 128, 4096]
        x = self.classifier(x)  # [b, n_classes, 4096]
        x = F.log_softmax(x, dim=1)  # [b, n_classes, 4096]
        x = x.permute(0, 2, 1)
        # l4 -> transf feature # changed l4_points for None
        return x, None


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.0):
        super(MLP, self).__init__()
        
        self.net = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, output_dim, kernel_size=1)
        )
    
    def forward(self, x):
        """
        x: Tensor of shape [B, input_dim, N] — e.g. concatenated view embeddings.        
        Returns:
            Tensor of shape [B, output_dim, N] — fused embeddings.
        """
        return self.net(x)
    

class UNetSmall(nn.Module):
    def __init__(self, n_channels, n_classes):
        """
        n_channels: Input image channels (e.g., 3 for RGB)
        n_classes: Output segmentation map channels (e.g., 1 or more)
        """
        super().__init__()
        self.inc = DoubleConv(n_channels, 64)      # [B, 64, 256, 256]
        self.down1 = Down(64, 128)                 # [B, 128, 128, 128]
        self.down2 = Down(128, 256)                # [B, 256, 64, 64]
        self.up1 = Up(256 + 128, 128)              # [B, 128, 128, 128]
        self.up2 = Up(128 + 64, 64)                # [B, 64, 256, 256]
        # self.outc = nn.Conv2d(64, n_classes, kernel_size=1)  # [B, n_classes, 256, 256]

    def forward(self, x):
        x1 = self.inc(x)   # -> [B, 64, 256, 256]
        x2 = self.down1(x1)  # -> [B, 128, 128, 128]
        x3 = self.down2(x2)  # -> [B, 256, 64, 64]
        x = self.up1(x3, x2)  # -> [B, 128, 128, 128]
        x = self.up2(x, x1)   # -> [B, 64, 256, 256]
        return x  

class DoubleConv(nn.Module):
    """
    Applies two consecutive 3x3 convolutions with ReLU activation.
    Maintains the input spatial size due to padding=1.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),  # [B, out, H, W]
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),  # [B, out, H, W]
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class Down(nn.Module):
    """
    Downsampling: maxpool (halves H, W) + DoubleConv
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),  # Downscale spatial size by 2
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.block(x)

class Up(nn.Module):
    """
    Upsampling: bilinear interpolation or transpose conv, followed by DoubleConv.
    Concatenates skip connection before the conv.
    """
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=2, stride=2)

        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)

        # Match spatial dimensions of x1 and x2
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1], dim=1)  # Concatenate along channel dim
        return self.conv(x)


