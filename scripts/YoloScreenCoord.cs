/// <summary>
/// YOLO 检测结果 → 屏幕坐标还原。
/// 拷贝此文件到你的 C# 项目即可使用。
/// </summary>
public sealed class YoloBox
{
    public float Cx { get; set; }  // 归一化 0-1
    public float Cy { get; set; }
    public float W  { get; set; }
    public float H  { get; set; }
    public int ClassId { get; set; }
    public float Confidence { get; set; }

    /// <summary>
    /// 还原到屏幕物理像素坐标。
    /// </summary>
    /// <param name="info">来自 screen_coords.json 的裁剪参数。</param>
    /// <returns>(x, y, width, height) 屏幕像素值。</returns>
    public (int X, int Y, int W, int H) ToScreen(CropInfo info)
    {
        // 1. 裁剪图坐标 → 原始截图坐标
        float imgX = Cx * info.CropWidth  + info.CropLeft;
        float imgY = Cy * info.CropHeight + info.CropTop;
        float imgW = W  * info.CropWidth;
        float imgH = H  * info.CropHeight;

        // 2. 原始截图坐标 → 手机屏幕坐标
        int scrX = (int)(imgX * info.ScaleX);
        int scrY = (int)(imgY * info.ScaleY);
        int scrW = (int)(imgW * info.ScaleX);
        int scrH = (int)(imgH * info.ScaleY);

        return (scrX, scrY, scrW, scrH);
    }
}

/// <summary>裁剪参数，从 screen_coords.json 解析。</summary>
public sealed class CropInfo
{
    public int CropLeft { get; set; }
    public int CropTop { get; set; }
    public int CropWidth { get; set; }
    public int CropHeight { get; set; }
    public float ScaleX { get; set; }
    public float ScaleY { get; set; }
}
