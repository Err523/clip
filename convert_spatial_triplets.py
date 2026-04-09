"""
将空间关系三元组转换为 CLIP 格式的数据集
- 文本：头实体 关系 尾实体（如 "New_York_metropolitan_area Contains Radnor_Township"）
- 向量对：头实体向量 + 尾实体向量

用法：
    python convert_spatial_triplets.py \
        --triplet-file D:/fzu/spatial_relations_merged.txt \
        --vector-file D:/fzu/entity_embedding_20ep.npy \
        --gpkg-file D:/fzu/my_data.gpkg \
        --output-dir D:/fzu/clip_format/
"""

import argparse
import json
import os
import numpy as np
import pandas as pd


def load_triplets(triplet_file):
    """
    加载三元组文件，跳过中文表头行
    """
    triplets = []
    entities = set()

    # 尝试不同编码
    for encoding in ['utf-8', 'utf-8-sig', 'gbk', 'gb2312']:
        try:
            with open(triplet_file, 'r', encoding=encoding) as f:
                for i, line in enumerate(f):
                    parts = line.strip().split('\t')
                    if len(parts) == 3:
                        head, relation, tail = parts
                        entities.add(head)
                        entities.add(tail)
                        triplets.append((head, relation, tail))
            break
        except UnicodeDecodeError:
            continue

    print(f"Loaded {len(triplets)} triplets, {len(entities)} unique entities")
    return triplets, entities


def load_gpkg_index(gpkg_file):
    """
    从 GeoPackage 文件读取实体名称到索引的映射

    Args:
        gpkg_file: .gpkg 文件路径

    Returns:
        dict: name -> index 的映射字典
    """
    try:
        import geopandas as gpd
    except ImportError:
        print("需要安装 geopandas: pip install geopandas")
        return None

    gdf = gpd.read_file(gpkg_file)
    print(f"Loaded {len(gdf)} entities from {gpkg_file}")

    # 使用 name 列作为键，索引为 id-1（如果 id 从 1 开始）
    name_to_index = {}

    if 'id' in gdf.columns and 'name' in gdf.columns:
        for idx, row in gdf.iterrows():
            name = row['name']
            entity_id = row['id']
            # 索引从 0 开始
            name_to_index[name] = entity_id - 1 if entity_id > 0 else entity_id

        print(f"Created index mapping for {len(name_to_index)} entities from gpkg")

        # 验证索引
        indices = sorted(name_to_index.values())
        if indices == list(range(len(indices))):
            print("Index is contiguous from 0 to N-1")
        else:
            print(f"WARNING: Index may not be contiguous. Min: {min(indices)}, Max: {max(indices)}")

    return name_to_index


def create_entity_mapping(entities, vector_matrix):
    """
    创建实体到索引的映射（备用方法）

    假设向量矩阵的每一行对应一个实体，按字母顺序排列。
    """
    entity_list = sorted(list(entities))

    # 检查向量维度
    num_entities = len(entity_list)
    vec_rows = vector_matrix.shape[0]

    print(f"Vector matrix rows: {vec_rows}, Unique entities: {num_entities}")

    if vec_rows < num_entities:
        print(f"WARNING: Vector matrix has fewer rows ({vec_rows}) than unique entities ({num_entities})")
        # 只使用前 vec_rows 个实体
        entity_list = entity_list[:vec_rows]

    # 构建映射：实体名 -> 行索引（按字母顺序）
    name_to_index = {name: idx for idx, name in enumerate(entity_list)}

    return entity_list, name_to_index


def get_vector_pairs(name_to_index, vector_matrix, head, tail):
    """获取头尾实体的向量对"""
    if head not in name_to_index or tail not in name_to_index:
        return None, None

    idx_head = name_to_index[head]
    idx_tail = name_to_index[tail]

    vec_head = vector_matrix[idx_head]
    vec_tail = vector_matrix[idx_tail]

    return vec_head, vec_tail


def convert_to_clip_format(triplet_file, vector_file, output_dir, gpkg_file=None):
    """
    将三元组转换为 CLIP 格式
    """
    os.makedirs(output_dir, exist_ok=True)

    # 加载向量矩阵
    print(f"Loading vector matrix from {vector_file}...")
    vector_matrix = np.load(vector_file)
    print(f"Vector matrix shape: {vector_matrix.shape}")

    # 加载三元组
    print(f"Loading triplets from {triplet_file}...")
    triplets, entities = load_triplets(triplet_file)

    # 获取实体到索引的映射
    if gpkg_file and os.path.exists(gpkg_file):
        name_to_index = load_gpkg_index(gpkg_file)
    else:
        print("No gpkg file provided or file not found, using alphabetical mapping")
        _, name_to_index = create_entity_mapping(entities, vector_matrix)

    # 构建关系映射
    relations = sorted(list(set(t[1] for t in triplets)))
    relation_to_idx = {rel: idx for idx, rel in enumerate(relations)}
    print(f"Found {len(relations)} relation types: {relations}")

    # 检查向量维度是否匹配
    vec_rows = vector_matrix.shape[0]
    mapped_entities = len(name_to_index)
    print(f"Vector matrix rows: {vec_rows}, Mapped entities: {mapped_entities}")

    if vec_rows < mapped_entities:
        print(f"WARNING: Vector matrix has fewer rows ({vec_rows}) than mapped entities ({mapped_entities})")

    # 准备数据
    captions_data = []
    head_vectors = []
    tail_vectors = []
    skipped = 0
    skipped_entities = set()

    for head, relation, tail in triplets:
        vec_head, vec_tail = get_vector_pairs(name_to_index, vector_matrix, head, tail)

        if vec_head is None:
            skipped += 1
            skipped_entities.add(head)
            skipped_entities.add(tail)
            continue

        # 构建文本描述
        caption = f"{head} {relation} {tail}"

        captions_data.append({
            'caption': caption,
            'head': head,
            'relation': relation,
            'tail': tail,
            'label': relation,
            'label_idx': relation_to_idx[relation]
        })
        head_vectors.append(vec_head)
        tail_vectors.append(vec_tail)

    if skipped > 0:
        print(f"Skipped {skipped} triplets due to missing vectors")
        print(f"Skipped entities sample: {list(skipped_entities)[:5]}")

    # 保存
    print(f"\nSaving to {output_dir}...")

    # 1. captions.csv
    df = pd.DataFrame(captions_data)
    df.to_csv(os.path.join(output_dir, 'captions.csv'), index=False)
    print(f"  - captions.csv: {len(df)} rows")

    # 2. head_vectors.npy
    head_vectors = np.array(head_vectors)
    np.save(os.path.join(output_dir, 'head_vectors.npy'), head_vectors)
    print(f"  - head_vectors.npy: shape {head_vectors.shape}")

    # 3. tail_vectors.npy
    tail_vectors = np.array(tail_vectors)
    np.save(os.path.join(output_dir, 'tail_vectors.npy'), tail_vectors)
    print(f"  - tail_vectors.npy: shape {tail_vectors.shape}")

    # 4. relations.json
    with open(os.path.join(output_dir, 'relations.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'relation_to_idx': relation_to_idx,
            'idx_to_relation': {str(idx): rel for rel, idx in relation_to_idx.items()},
            'num_relations': len(relations)
        }, f, ensure_ascii=False, indent=2)
    print(f"  - relations.json: {len(relations)} relations")

    # 5. metadata.json
    metadata = {
        'vector_dim': head_vectors.shape[1],
        'num_samples': len(captions_data),
        'num_relations': len(relations),
        'relation_types': relations,
        'source_triplet_file': triplet_file,
        'source_vector_file': vector_file,
        'source_gpkg_file': gpkg_file,
    }
    with open(os.path.join(output_dir, 'metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
    print(f"  - metadata.json")

    print(f"\nConversion complete! Output directory: {output_dir}")
    print("\nFiles created:")
    print("  captions.csv      - 文本描述（含标签）")
    print("  head_vectors.npy  - 头实体向量矩阵 (N x D)")
    print("  tail_vectors.npy  - 尾实体向量矩阵 (N x D)")
    print("  relations.json   - 关系类型映射")
    print("  metadata.json     - 元信息")


def main():
    parser = argparse.ArgumentParser(description='Convert spatial triplets to CLIP format')
    parser.add_argument('--triplet-file', type=str, required=True,
                        help='Path to triplet file (format: head\trelation\ttail)')
    parser.add_argument('--vector-file', type=str, required=True,
                        help='Path to vector matrix (.npy file)')
    parser.add_argument('--gpkg-file', type=str, default=None,
                        help='Path to GeoPackage file for entity index mapping')
    parser.add_argument('--output-dir', type=str, required=True,
                        help='Output directory for converted data')

    args = parser.parse_args()

    convert_to_clip_format(
        args.triplet_file,
        args.vector_file,
        args.output_dir,
        args.gpkg_file
    )


if __name__ == '__main__':
    main()
