
def fixed_load_site_information(csv_path, subjects):
    """修复后的站点信息加载函数"""

    # 读取CSV文件（尝试多种编码）
    encodings = ['utf-8', 'gbk', 'gb2312', 'latin1']
    site_df = None

    for encoding in encodings:
        try:
            site_df = pd.read_csv(csv_path, encoding=encoding)
            break
        except UnicodeDecodeError:
            continue

    if site_df is None:
        print("无法读取CSV文件")
        return subjects

    # 标准化列名
    site_df.columns = site_df.columns.str.strip().str.upper()

    # 确保必要的列存在
    required_columns = ['SUB_ID', 'SITE_ID', 'DX_GROUP']
    if not all(col in site_df.columns for col in required_columns):
        print("CSV文件缺少必要的列")
        return subjects

    # 创建灵活的ID映射
    site_mapping = {}

    for _, row in site_df.iterrows():
        raw_id = str(row['SUB_ID']).strip()

        # 生成多种可能的ID格式
        possible_formats = set()

        # 原始格式
        possible_formats.add(raw_id)

        # 数字处理
        if raw_id.isdigit():
            # 去除前导零
            possible_formats.add(str(int(raw_id)))
            # 各种填充格式
            for length in [5, 6, 7]:
                possible_formats.add(raw_id.zfill(length))

        # 为每种格式存储信息
        for fmt in possible_formats:
            site_mapping[fmt] = {
                'site_id': str(row['SITE_ID']).strip(),
                'dx_group': int(row['DX_GROUP'])
            }

    # 匹配受试者
    matched_count = 0
    for subject in subjects:
        subject_id = subject['subject_id']
        matched = False

        # 尝试多种匹配方式
        for match_method in [
            lambda x: x,  # 直接匹配
            lambda x: x.lstrip('0') if x.isdigit() else x,  # 去除前导零
            lambda x: x.zfill(5) if x.isdigit() else x,  # 填充到5位
            lambda x: x.zfill(6) if x.isdigit() else x,  # 填充到6位
            lambda x: x.zfill(7) if x.isdigit() else x,  # 填充到7位
        ]:
            try:
                test_id = match_method(subject_id)
                if test_id in site_mapping:
                    info = site_mapping[test_id]
                    subject['site_id'] = info['site_id']
                    subject['original_dx_group'] = info['dx_group']
                    matched_count += 1
                    matched = True
                    break
            except:
                continue

        if not matched:
            subject['site_id'] = 'UNKNOWN'
            subject['original_dx_group'] = subject['label']

    print(f"成功匹配 {matched_count}/{len(subjects)} 个受试者")
    return subjects
