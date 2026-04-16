import torch


def create_padding_mask(seq, pad_idx=0):
    """
    创建填充掩码 (Padding Mask)
    
    作用：
    -----
    遮蔽输入序列中的 padding 位置，防止模型关注无意义的填充 token
    
    数学原理：
    ---------
    mask[i, j] = 0  if seq[i, j] == pad_idx  # padding 位置
    mask[i, j] = 1  otherwise                 # 有效位置
    
    在注意力计算中：
    scores = scores.masked_fill(mask == 0, -1e9)
    这样 padding 位置的注意力权重会接近 0
    
    参数说明：
    ----------
    seq : torch.Tensor
        输入序列，通常是 token IDs
        形状: (batch_size, seq_len)
        
        示例：
        seq = [[1, 2, 3, 0, 0],    # 0 是 padding
               [4, 5, 0, 0, 0]]
    
    pad_idx : int
        Padding token 的索引
        默认值: 0
    
    返回：
    ------
    mask : torch.Tensor
        填充掩码
        形状: (batch_size, 1, 1, seq_len)
        
        为什么是这个形状？
        - batch_size: 批次维度
        - 第2、3维为1: 广播机制，适配多头注意力的 (B, H, L_q, L_k)
        - seq_len: 序列长度维度
        
        示例输出（对应上面的 seq）：
        mask = [[[[1, 1, 1, 0, 0]]],    # 批次0
                [[[1, 1, 0, 0, 0]]]]    # 批次1
        形状: (2, 1, 1, 5)
    
    维度变化详解：
    -------------
    步骤 1: seq != pad_idx
      输入: (batch_size, seq_len)
      操作: 逐元素比较
      输出: (batch_size, seq_len)  # bool 类型
      
      示例：
      seq = [[1, 2, 3, 0, 0],
             [4, 5, 0, 0, 0]]
      
      seq != 0 → [[True, True, True, False, False],
                  [True, True, False, False, False]]
    
    步骤 2: .unsqueeze(1).unsqueeze(2)
      输入: (batch_size, seq_len)
      操作: 在第1维和第2维插入大小为1的维度
      输出: (batch_size, 1, 1, seq_len)
      
      示例：
      [[True, True, True, False, False]]
      ↓ unsqueeze(1)
      [[[True, True, True, False, False]]]
      ↓ unsqueeze(2)
      [[[[True, True, True, False, False]]]]
    
    步骤 3: .long()
      输入: (batch_size, 1, 1, seq_len)  # bool 类型
      操作: 转换为 long 类型 (True→1, False→0)
      输出: (batch_size, 1, 1, seq_len)  # long 类型
      
      示例：
      [[[[1, 1, 1, 0, 0]]]]
    
    数值示例：
    ---------
    假设 batch_size=2, seq_len=5
    
    输入 seq:
    [[1, 2, 3, 0, 0],    # "I love AI" + padding
     [4, 5, 0, 0, 0]]    # "Hello" + padding
    
    输出 mask:
    [[[[1, 1, 1, 0, 0]]],   # 批次0：前3个词有效，后2个padding
     [[[1, 1, 0, 0, 0]]]]   # 批次1：前2个词有效，后3个padding
    
    形状: (2, 1, 1, 5)
    
    在注意力中的应用：
    ----------------
    # 注意力分数
    scores = Q @ K.transpose(-2, -1) / sqrt(d_k)
    # 形状: (B, H, L_q, L_k) = (2, 8, 5, 5)
    
    # 应用掩码（广播机制）
    # mask: (2, 1, 1, 5) 自动广播到 (2, 8, 5, 5)
    scores = scores.masked_fill(mask == 0, -1e9)
    
    # 结果：padding 列的分数变为 -1e9
    # softmax 后这些位置的概率接近 0
    """
    
    # ===== 第1步：创建布尔掩码 =====
    # seq: (batch_size, seq_len)
    # seq != pad_idx: (batch_size, seq_len)  # bool 类型
    # True 表示有效位置，False 表示 padding
    mask = (seq != pad_idx)
    
    # ===== 第2步：扩展维度以适配注意力计算 =====
    # mask: (batch_size, seq_len)
    # .unsqueeze(1): (batch_size, 1, seq_len)
    # .unsqueeze(2): (batch_size, 1, 1, seq_len)
    # 这样可以在注意力计算中正确广播
    mask = mask.unsqueeze(1).unsqueeze(2)
    
    # ===== 第3步：转换为 long 类型 =====
    # mask: (batch_size, 1, 1, seq_len)  # bool → long
    # True → 1, False → 0
    mask = mask.long()
    
    return mask


def create_lookahead_mask(size):
    """
    创建前瞻掩码 (Look-ahead Mask) / 因果掩码 (Causal Mask)
    
    作用：
    -----
    在解码器中防止当前位置看到未来位置的信息
    确保自回归生成时的因果性
    
    数学原理：
    ---------
    mask[i, j] = 0  if j > i  # 未来位置（需要遮蔽）
    mask[i, j] = 1  otherwise  # 当前及过去位置（保留）
    
    这是一个下三角矩阵（包括对角线）
    
    参数说明：
    ----------
    size : int
        序列长度
    
    返回：
    ------
    mask : torch.Tensor
        前瞻掩码
        形状: (1, 1, size, size)
        
        为什么是这个形状？
        - 前两个维度为1: 广播到 (B, H, L, L)
        - 最后两个维度: (size, size) 的方阵
        
        示例（size=4）：
        mask = [[[[1, 0, 0, 0],    # 位置0只能看到自己
                  [1, 1, 0, 0],    # 位置1能看到位置0和1
                  [1, 1, 1, 0],    # 位置2能看到位置0、1、2
                  [1, 1, 1, 1]]]]  # 位置3能看到所有位置
        形状: (1, 1, 4, 4)
    
    维度变化详解：
    -------------
    步骤 1: torch.triu(torch.ones(size, size), diagonal=1)
      操作: 创建上三角矩阵（对角线以上为1，其他为0）
      输出: (size, size)
      
      示例（size=4）：
      [[0, 1, 1, 1],    # 对角线以上为1
       [0, 0, 1, 1],
       [0, 0, 0, 1],
       [0, 0, 0, 0]]
    
    步骤 2: == 1
      操作: 布尔比较
      输出: (size, size)  # bool 类型
      
      示例：
      [[False, True,  True, True ],
       [False, False, True, True ],
       [False, False, False, True ],
       [False, False, False, False]]
    
    步骤 3: ~ (取反)
      操作: 逻辑非
      输出: (size, size)  # bool 类型
      
      示例：
      [[True,  False, False, False],  # ← 下三角矩阵（包括对角线）
       [True,  True,  False, False],
       [True,  True,  True,  False],
       [True,  True,  True,  True ]]
    
    步骤 4: .unsqueeze(0).unsqueeze(0)
      操作: 在前两个维度插入大小为1的维度
      输出: (1, 1, size, size)
      
      示例：
      [[[[True,  False, False, False],
         [True,  True,  False, False],
         [True,  True,  True,  False],
         [True,  True,  True,  True ]]]]
    
    步骤 5: .long()
      操作: 转换为 long 类型
      输出: (1, 1, size, size)
      
      示例：
      [[[[1, 0, 0, 0],
         [1, 1, 0, 0],
         [1, 1, 1, 0],
         [1, 1, 1, 1]]]]
    
    数值示例：
    ---------
    size = 5
    
    输出 mask:
    [[[[1, 0, 0, 0, 0],    # 位置0：只能看到位置0
       [1, 1, 0, 0, 0],    # 位置1：能看到位置0-1
       [1, 1, 1, 0, 0],    # 位置2：能看到位置0-2
       [1, 1, 1, 1, 0],    # 位置3：能看到位置0-3
       [1, 1, 1, 1, 1]]]]  # 位置4：能看到位置0-4
    
    形状: (1, 1, 5, 5)
    
    在注意力中的应用：
    ----------------
    # 解码器自注意力
    scores = Q @ K.transpose(-2, -1) / sqrt(d_k)
    # 形状: (B, H, L, L) = (2, 8, 5, 5)
    
    # 应用前瞻掩码（广播机制）
    # mask: (1, 1, 5, 5) 自动广播到 (2, 8, 5, 5)
    scores = scores.masked_fill(mask == 0, -1e9)
    
    # 结果：
    # - 位置0 只能关注位置0
    # - 位置1 只能关注位置0-1
    # - 位置2 只能关注位置0-2
    # - ...
    # 这确保了生成第 t 个词时，只能看到前 t-1 个词
    """
    
    # ===== 第1步：创建上三角矩阵 =====
    # torch.ones(size, size): (size, size) 全1矩阵
    # torch.triu(..., diagonal=1): 保留对角线以上的部分
    # diagonal=1 表示从主对角线的上方开始
    # 输出: (size, size)
    mask = torch.triu(torch.ones(size, size), diagonal=1)
    
    # ===== 第2步：转换为布尔掩码并取反 =====
    # mask == 1: (size, size)  # bool 类型，上三角为True
    # ~: 取反，得到下三角（包括对角线）为True
    # 输出: (size, size)  # bool 类型
    mask = ~(mask == 1)
    
    # ===== 第3步：扩展维度 =====
    # .unsqueeze(0): (1, size, size)
    # .unsqueeze(0): (1, 1, size, size)
    # 这样可以在注意力计算中广播到 (B, H, L, L)
    mask = mask.unsqueeze(0).unsqueeze(0)
    
    # ===== 第4步：转换为 long 类型 =====
    # mask: (1, 1, size, size)  # bool → long
    mask = mask.long()
    
    return mask


def create_combined_mask(tgt_seq, pad_idx=0):
    """
    创建解码器的组合掩码（填充掩码 + 前瞻掩码）
    
    作用：
    -----
    同时处理两种遮蔽：
    1. 填充遮蔽：忽略 padding 位置
    2. 前瞻遮蔽：防止看到未来位置
    
    数学原理：
    ---------
    combined_mask = padding_mask AND look-ahead mask
    
    只有同时满足以下两个条件的位置才会被保留：
    - 不是 padding
    - 不是未来位置
    
    参数说明：
    ----------
    tgt_seq : torch.Tensor
        目标序列（解码器输入）
        形状: (batch_size, tgt_len)
    
    pad_idx : int
        Padding token 的索引
        默认值: 0
    
    返回：
    ------
    combined_mask : torch.Tensor
        组合掩码
        形状: (batch_size, 1, tgt_len, tgt_len)
    
    计算流程：
    ---------
    步骤 1: 创建填充掩码
      padding_mask = create_padding_mask(tgt_seq, pad_idx)
      形状: (batch_size, 1, 1, tgt_len)
    
    步骤 2: 创建前瞻掩码
      look-ahead_mask = create_lookahead_mask(tgt_len)
      形状: (1, 1, tgt_len, tgt_len)
    
    步骤 3: 组合两个掩码（逻辑与）
      combined_mask = padding_mask & look-ahead_mask
      形状: (batch_size, 1, tgt_len, tgt_len)
      
      广播机制：
      - padding_mask: (B, 1, 1, L) 广播到 (B, 1, L, L)
      - look-ahead_mask: (1, 1, L, L) 广播到 (B, 1, L, L)
      - 逐元素逻辑与
    
    数值示例：
    ---------
    假设 batch_size=1, tgt_len=4
    
    tgt_seq = [[1, 2, 0, 0]]  # "A B <pad> <pad>"
    
    padding_mask:
    [[[[1, 1, 0, 0]]]]  # 形状: (1, 1, 1, 4)
    
    look-ahead_mask:
    [[[[1, 0, 0, 0],
       [1, 1, 0, 0],
       [1, 1, 1, 0],
       [1, 1, 1, 1]]]]  # 形状: (1, 1, 4, 4)
    
    combined_mask（广播后逐元素相乘）:
    [[[[1, 0, 0, 0],    # 位置0：能看到位置0，且位置0不是padding
       [1, 1, 0, 0],    # 位置1：能看到位置0-1，且都不是padding
       [0, 0, 0, 0],    # 位置2：是padding，全部遮蔽
       [0, 0, 0, 0]]]]  # 位置3：是padding，全部遮蔽
    形状: (1, 1, 4, 4)
    
    在注意力中的应用：
    ----------------
    # 解码器 masked self-attention
    scores = Q @ K.transpose(-2, -1) / sqrt(d_k)
    # 形状: (B, H, L, L)
    
    # 应用组合掩码
    scores = scores.masked_fill(combined_mask == 0, -1e9)
    
    # 效果：
    # - 位置0 只能看到位置0（如果不是padding）
    # - 位置1 只能看到位置0-1（如果都不是padding）
    # - padding 位置完全不可见
    """
    
    # ===== 第1步：创建填充掩码 =====
    # tgt_seq: (batch_size, tgt_len)
    # padding_mask: (batch_size, 1, 1, tgt_len)
    padding_mask = create_padding_mask(tgt_seq, pad_idx)
    
    # ===== 第2步：创建前瞻掩码 =====
    # tgt_len: int
    # look-ahead_mask: (1, 1, tgt_len, tgt_len)
    tgt_len = tgt_seq.size(1)
    look_ahead_mask = create_lookahead_mask(tgt_len)
    
    # ===== 第3步：组合两个掩码 =====
    # padding_mask: (batch_size, 1, 1, tgt_len)
    # look-ahead_mask: (1, 1, tgt_len, tgt_len)
    # 
    # 广播机制：
    # padding_mask 从 (B, 1, 1, L) 广播到 (B, 1, L, L)
    # look-ahead_mask 从 (1, 1, L, L) 广播到 (B, 1, L, L)
    # 
    # 逻辑与运算：
    # combined_mask[i, j, k, l] = padding_mask[i, j, k, l] AND look-ahead_mask[i, j, k, l]
    # 
    # combined_mask: (batch_size, 1, tgt_len, tgt_len)
    combined_mask = padding_mask & look_ahead_mask
    
    return combined_mask
