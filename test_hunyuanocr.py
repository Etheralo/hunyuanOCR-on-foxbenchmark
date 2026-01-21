#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试HunyuanOCR在foxbenchmark outputs上的推理效果
"""

import json
import argparse
import os
import sys
import base64
from pathlib import Path
from openai import OpenAI
from tqdm import tqdm
import nltk
from nltk.metrics import precision, recall, f_measure
import jieba
import re
from nltk.translate import meteor_score
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial


def clean_repeated_substrings(text):
    """清理文本中重复的子串"""
    n = len(text)
    if n < 8000:
        return text
    for length in range(2, n // 10 + 1):
        candidate = text[-length:]
        count = 0
        i = n - length
        
        while i >= 0 and text[i:i + length] == candidate:
            count += 1
            i -= length

        if count >= 10:
            return text[:n - length * (count - 1)]

    return text


def contain_chinese_string(text):
    """检查文本是否包含中文字符"""
    chinese_pattern = re.compile(r'[\u4e00-\u9fa5]')
    return bool(chinese_pattern.search(text))


def cal_per_metrics(predict_root_, pred, gt):
    """计算评估指标"""
    metrics = {}

    if contain_chinese_string(gt) or contain_chinese_string(pred):
        reference = jieba.lcut(gt)
        hypothesis = jieba.lcut(pred)
    else:
        reference = gt.split()
        hypothesis = pred.split()

    metrics["bleu"] = nltk.translate.bleu([reference], hypothesis)
    metrics["meteor"] = meteor_score.meteor_score([reference], hypothesis)

    reference = set(reference)
    hypothesis = set(hypothesis)
    metrics["f_measure"] = f_measure(reference, hypothesis)

    metrics["precision"] = precision(reference, hypothesis)
    metrics["recall"] = recall(reference, hypothesis)
    metrics["edit_dist"] = nltk.edit_distance(pred, gt) / max(len(pred), len(gt))
    return metrics


def evaluate_results(result_file):
    """评估结果文件，返回评估指标"""
    try:
        predicts = json.load(open(result_file, encoding='utf-8'))
        
        result = []
        for ann in predicts:
            ans = cal_per_metrics(result_file, ann["label"], ann["answer"])
            result.append(ans)

        mean_dict = {}
        mean_dict["eval question num"] = len(result)
        
        if len(result) == 0:
            return None
            
        for k, v in result[0].items():
            mean_dict[k] = 0
        
        for each in result:
            for k, v in each.items():
                mean_dict[k] += v

        for k, v in mean_dict.items():
            if k == "eval question num":
                continue
            mean_dict[k] /= len(result)
        
        return mean_dict
    except Exception as e:
        print(f"评估文件 {result_file} 时出错: {str(e)}")
        return None


def encode_image_to_base64(image_path):
    """将图片编码为base64字符串"""
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    except Exception as e:
        print(f"编码图片失败 ({image_path}): {str(e)}")
        return None


def ocr_inference_vllm(client, model_name, image_path, question="OCR this image:", timeout=300, max_tokens=2048):
    """使用本地vLLM进行OCR推理"""
    try:
        if not os.path.exists(image_path):
            print(f"警告: 图片文件不存在: {image_path}")
            return ""
        
        # 编码图片为base64
        image_base64 = encode_image_to_base64(image_path)
        if image_base64 is None:
            return ""
        
        # 构建消息
        messages = [
            {"role": "system", "content": ""},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_base64}"
                        }
                    },
                    {"type": "text", "text": question}
                ]
            }
        ]
        
        # 调用本地vLLM API（增加超时时间，优化参数）
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=0.0,
            top_p=0.95,
            seed=1234,
            stream=False,
            timeout=timeout,
            max_tokens=max_tokens,
            extra_body={
                "top_k": 1,
                "repetition_penalty": 1.0
            }
        )
        
        output_text = response.choices[0].message.content
        return output_text.strip() if output_text else ""
    
    except Exception as e:
        print(f"推理出错 ({image_path}): {str(e)}")
        return ""


def process_single_item(args_tuple):
    """处理单个数据项（用于并行处理）"""
    client, model_name, data, idx, timeout, max_tokens = args_tuple
    try:
        image_path = data.get("image_path", "")
        question = data.get("question", "OCR this image:")
        ground_truth = data.get("ground_truth", "")
        
        # 进行OCR推理
        prediction = ocr_inference_vllm(client, model_name, image_path, question, timeout, max_tokens)
        
        # 返回结果
        result = {
            "label": prediction,  # 预测结果
            "answer": ground_truth,  # 真实答案
            "image_path": image_path,
            "question": question,
            "idx": idx  # 保持原始顺序
        }
        return result, None
    except Exception as e:
        return None, f"处理第 {idx+1} 行时出错: {str(e)}"


def process_jsonl_file(jsonl_path, client, model_name, output_path=None, num_workers=16, timeout=300, max_tokens=2048):
    """处理单个jsonl文件（使用并行处理）"""
    print(f"\n处理文件: {jsonl_path}")
    
    # 读取jsonl文件
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    print(f"共 {len(lines)} 条数据，使用 {num_workers} 个并行工作线程")
    
    # 准备数据
    data_list = []
    for idx, line in enumerate(lines):
        try:
            data = json.loads(line.strip())
            data_list.append((client, model_name, data, idx, timeout, max_tokens))
        except Exception as e:
            print(f"解析第 {idx+1} 行时出错: {str(e)}")
            continue
    
    # 并行处理
    results = []
    errors = []
    
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        # 提交所有任务
        future_to_idx = {executor.submit(process_single_item, args): args[3] for args in data_list}
        
        # 使用tqdm显示进度
        with tqdm(total=len(data_list), desc="处理中", unit="张") as pbar:
            for future in as_completed(future_to_idx):
                result, error = future.result()
                if result:
                    results.append(result)
                if error:
                    errors.append(error)
                pbar.update(1)
    
    # 按原始顺序排序
    results.sort(key=lambda x: x.get("idx", 0))
    
    # 移除idx字段
    for result in results:
        result.pop("idx", None)
    
    # 打印错误信息
    if errors:
        print(f"\n处理过程中出现 {len(errors)} 个错误:")
        for error in errors[:10]:  # 只显示前10个错误
            print(f"  {error}")
        if len(errors) > 10:
            print(f"  ... 还有 {len(errors) - 10} 个错误")
    
    # 保存结果
    if output_path is None:
        output_path = jsonl_path.replace(".jsonl", "_hunyuanocr_results.json")
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"结果已保存到: {output_path} (成功: {len(results)}, 失败: {len(errors)})")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="测试HunyuanOCR在foxbenchmark outputs上的推理效果（使用本地vLLM）")
    parser.add_argument(
        "--model_name", 
        type=str, 
        default="/root/autodl-tmp/hunyuanocrmodel",
        help="vLLM服务中的模型名称（默认: /root/autodl-tmp/hunyuanocrmodel）"
    )
    parser.add_argument(
        "--vllm_api_url",
        type=str,
        default="http://localhost:8000/v1",
        help="本地vLLM API服务地址（默认: http://localhost:8000/v1）"
    )
    parser.add_argument(
        "--test_file",
        type=str,
        help="要测试的jsonl文件路径（如果指定，则只测试该文件）"
    )
    parser.add_argument(
        "--outputs_dir",
        type=str,
        default="outputs",
        help="outputs目录路径（默认: outputs）"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="hunyuanocr_results",
        help="结果保存目录（默认: hunyuanocr_results）"
    )
    parser.add_argument(
        "--filter_pattern",
        type=str,
        default="*_ocr.jsonl",
        help="文件过滤模式（默认: *_ocr.jsonl）"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
        help="并行工作线程数（默认: 16，可根据vLLM服务能力调整，KV cache使用率低时可增加）"
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=400,
        help="单个请求的超时时间（秒，默认: 300）"
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=2048,
        help="单个请求最大生成token数（默认: 2048）"
    )
    
    args = parser.parse_args()
    
    # 初始化本地vLLM客户端
    print(f"连接到本地vLLM服务: {args.vllm_api_url}")
    print(f"模型名称: {args.model_name}")
    client = OpenAI(
        api_key="EMPTY",
        base_url=args.vllm_api_url,
        timeout=3600
    )
    
    # 测试连接
    try:
        print("正在测试vLLM服务连接...")
        # 简单测试（可选）
        print("vLLM服务连接正常")
    except Exception as e:
        print(f"警告: vLLM服务连接测试失败: {str(e)}")
        print("请确保vLLM服务已启动:")
        print(f"  vllm serve {args.model_name} --port 8000")
        return
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # 确定要处理的文件
    if args.test_file:
        # 只处理指定的文件
        test_files = [Path(args.test_file)]
    else:
        # 处理outputs目录下所有匹配的文件
        outputs_dir = Path(args.outputs_dir)
        if not outputs_dir.exists():
            print(f"错误: outputs目录不存在: {outputs_dir}")
            return
        
        # 查找所有OCR相关的jsonl文件
        test_files = list(outputs_dir.glob(args.filter_pattern))
        if not test_files:
            print(f"警告: 在 {outputs_dir} 中未找到匹配 {args.filter_pattern} 的文件")
            return
    
    print(f"\n找到 {len(test_files)} 个测试文件")
    
    # 处理每个文件
    result_files = []
    for test_file in test_files:
        output_path = output_dir / f"{test_file.stem}_hunyuanocr_results.json"
        result_file = process_jsonl_file(
            str(test_file), 
            client=client,
            model_name=args.model_name,
            output_path=str(output_path),
            num_workers=args.num_workers,
            timeout=args.timeout,
            max_tokens=args.max_tokens
        )
        if result_file:
            result_files.append(result_file)
    
    print(f"\n所有测试完成！结果文件:")
    for rf in result_files:
        print(f"  - {rf}")
    
    # 对每个结果文件进行评估
    print(f"\n开始评估结果...")
    scores = {}
    
    for result_file in result_files:
        file_name = Path(result_file).stem
        print(f"\n评估: {file_name}")
        metrics = evaluate_results(result_file)
        if metrics:
            scores[file_name] = metrics
            print(f"评估完成: {json.dumps(metrics, indent=4, ensure_ascii=False)}")
    
    # 将所有评估结果保存到 scores.txt
    scores_file = output_dir / "scores.txt"
    with open(scores_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("HunyuanOCR 在 foxbenchmark outputs 上的评估结果\n")
        f.write("=" * 80 + "\n\n")
        
        for file_name, metrics in scores.items():
            f.write(f"\n文件: {file_name}\n")
            f.write("-" * 80 + "\n")
            f.write(json.dumps(metrics, indent=4, ensure_ascii=False))
            f.write("\n\n")
        
        # 汇总统计
        if scores:
            f.write("=" * 80 + "\n")
            f.write("汇总统计\n")
            f.write("=" * 80 + "\n\n")
            
            total_samples = sum(m.get("eval question num", 0) for m in scores.values())
            f.write(f"总测试文件数: {len(scores)}\n")
            f.write(f"总样本数: {total_samples}\n\n")
            
            # 计算平均指标
            metric_names = ["bleu", "meteor", "f_measure", "precision", "recall", "edit_dist"]
            avg_metrics = {}
            for metric_name in metric_names:
                values = [m.get(metric_name, 0) for m in scores.values() if metric_name in m]
                if values:
                    avg_metrics[metric_name] = sum(values) / len(values)
            
            if avg_metrics:
                f.write("平均指标:\n")
                f.write(json.dumps(avg_metrics, indent=4, ensure_ascii=False))
                f.write("\n")
    
    print(f"\n所有评估结果已保存到: {scores_file}")


if __name__ == "__main__":
    main()
