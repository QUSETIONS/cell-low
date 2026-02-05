#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能病理诊断报告生成器
生成包含热力图、统计信息和诊断建议的HTML报告
"""

import os
import json
import base64
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from io import BytesIO
import logging

logger = logging.getLogger(__name__)

class ReportGenerator:
    """
    HTML报告生成器
    生成专业的病理诊断报告
    """

    def __init__(self):
        self.template_path = Path(__file__).parent / "templates"
        self.output_dir = Path("reports")
        self.output_dir.mkdir(exist_ok=True)

    def generate_final_report(self,
                            predictions: List[Dict],
                            statistics: Dict[str, Any],
                            training_history: List[Dict],
                            visualizations: Dict[str, str],  # 图片路径
                            wsi_info: Optional[Dict] = None,
                            output_path: Optional[str] = None) -> str:
        """
        生成最终诊断报告

        Args:
            predictions: 预测结果
            statistics: 统计信息
            training_history: 训练历史
            visualizations: 可视化图片路径
            wsi_info: WSI信息
            output_path: 输出路径（可选）

        Returns:
            生成的HTML报告路径
        """
        logger.info("Generating final diagnosis report...")

        # 生成报告文件名
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = self.output_dir / f"final_diagnosis_{timestamp}.html"

        # 准备报告数据
        report_data = {
            'title': '智能病理诊断报告',
            'generated_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'wsi_info': wsi_info or {},
            'statistics': statistics,
            'training_history': training_history,
            'predictions_summary': self._summarize_predictions(predictions),
            'visualizations': self._prepare_visualizations(visualizations),
            'diagnosis_assessment': self._generate_diagnosis_assessment(statistics),
            'recommendations': self._generate_recommendations(statistics)
        }

        # 生成HTML内容
        html_content = self._generate_html_content(report_data)

        # 保存报告
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        logger.info(f"Report generated successfully: {output_path}")
        return str(output_path)

    def _summarize_predictions(self, predictions: List[Dict]) -> Dict[str, Any]:
        """总结预测结果"""
        if not predictions:
            return {}

        # 转换为numpy数组便于计算
        confidences = np.array([p['confidence'] for p in predictions])
        tumor_probs = np.array([p['tumor_probability'] for p in predictions])
        labels = np.array([p['predicted_label'] for p in predictions])

        summary = {
            'total_cells': len(predictions),
            'tumor_cells': int(np.sum(labels == 1)),
            'normal_cells': int(np.sum(labels == 0)),
            'avg_confidence': float(np.mean(confidences)),
            'confidence_std': float(np.std(confidences)),
            'avg_tumor_probability': float(np.mean(tumor_probs)),
            'high_confidence_predictions': int(np.sum(confidences > 0.8)),
            'low_confidence_predictions': int(np.sum(confidences < 0.5)),
            'uncertain_predictions': int(np.sum((confidences >= 0.5) & (confidences <= 0.6))),
            'confidence_distribution': self._calculate_confidence_distribution(confidences),
            'tumor_probability_distribution': self._calculate_probability_distribution(tumor_probs)
        }

        return summary

    def _calculate_confidence_distribution(self, confidences: np.ndarray) -> Dict[str, int]:
        """计算置信度分布"""
        bins = [0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        labels = ['Very Low', 'Low', 'Medium-Low', 'Medium-High', 'High', 'Very High']

        distribution = {}
        for i, label in enumerate(labels):
            if i < len(bins) - 1:
                count = np.sum((confidences >= bins[i]) & (confidences < bins[i + 1]))
            else:
                count = np.sum(confidences >= bins[i])
            distribution[label] = int(count)

        return distribution

    def _calculate_probability_distribution(self, tumor_probs: np.ndarray) -> Dict[str, int]:
        """计算肿瘤概率分布"""
        bins = [0, 0.3, 0.5, 0.7, 0.9, 1.0]
        labels = ['Very Low', 'Low', 'Medium', 'High', 'Very High']

        distribution = {}
        for i, label in enumerate(labels):
            if i < len(bins) - 1:
                count = np.sum((tumor_probs >= bins[i]) & (tumor_probs < bins[i + 1]))
            else:
                count = np.sum(tumor_probs >= bins[i])
            distribution[label] = int(count)

        return distribution

    def _prepare_visualizations(self, visualizations: Dict[str, str]) -> Dict[str, str]:
        """准备可视化数据（转换为base64）"""
        prepared = {}

        for name, path in visualizations.items():
            if os.path.exists(path):
                try:
                    with open(path, 'rb') as f:
                        image_data = f.read()
                        encoded = base64.b64encode(image_data).decode('utf-8')
                        prepared[name] = f"data:image/png;base64,{encoded}"
                except Exception as e:
                    logger.error(f"Error encoding image {name}: {e}")
                    prepared[name] = ""
            else:
                logger.warning(f"Visualization file not found: {path}")
                prepared[name] = ""

        return prepared

    def _generate_diagnosis_assessment(self, statistics: Dict[str, Any]) -> Dict[str, Any]:
        """生成诊断评估"""
        tumor_burden = statistics.get('tumor_burden', 0)
        total_cells = statistics.get('total_cells', 0)
        high_risk_cells = statistics.get('high_risk_cells', 0)
        avg_confidence = statistics.get('avg_confidence', 0)

        # 风险等级评估
        if tumor_burden >= 0.5:
            risk_level = "High"
            risk_color = "#dc3545"
        elif tumor_burden >= 0.2:
            risk_level = "Medium"
            risk_color = "#ffc107"
        elif tumor_burden >= 0.05:
            risk_level = "Low-Medium"
            risk_color = "#fd7e14"
        else:
            risk_level = "Low"
            risk_color = "#28a745"

        assessment = {
            'risk_level': risk_level,
            'risk_color': risk_color,
            'tumor_burden_percentage': f"{tumor_burden * 100:.1f}%",
            'total_analyzed_cells': total_cells,
            'high_risk_percentage': f"{(high_risk_cells / total_cells * 100) if total_cells > 0 else 0:.1f}%",
            'analysis_confidence': f"{avg_confidence * 100:.1f}%",
            'quality_score': self._calculate_quality_score(statistics),
            'key_findings': self._generate_key_findings(statistics)
        }

        return assessment

    def _calculate_quality_score(self, statistics: Dict[str, Any]) -> Dict[str, Any]:
        """计算分析质量评分"""
        avg_confidence = statistics.get('avg_confidence', 0)
        high_conf_ratio = statistics.get('high_confidence_ratio', 0)

        # 质量评分 (0-100)
        base_score = avg_confidence * 60  # 基础分基于平均置信度
        confidence_bonus = high_conf_ratio * 30  # 高置信度比例加分
        cell_count_score = min(20, statistics.get('total_cells', 0) / 100)  # 细胞数量评分

        total_score = min(100, base_score + confidence_bonus + cell_count_score)

        quality_level = "Excellent" if total_score >= 85 else "Good" if total_score >= 70 else "Fair" if total_score >= 55 else "Poor"

        return {
            'score': f"{total_score:.1f}",
            'level': quality_level,
            'components': {
                'confidence': f"{avg_confidence * 100:.1f}%",
                'high_conf_ratio': f"{high_conf_ratio * 100:.1f}%",
                'cell_count': statistics.get('total_cells', 0)
            }
        }

    def _generate_key_findings(self, statistics: Dict[str, Any]) -> List[str]:
        """生成关键发现"""
        findings = []

        tumor_burden = statistics.get('tumor_burden', 0)
        total_cells = statistics.get('total_cells', 0)
        tumor_cells = statistics.get('tumor_cells', 0)

        if tumor_burden > 0.5:
            findings.append(f"高度恶性肿瘤负荷 ({tumor_burden*100:.1f}%)")
        elif tumor_burden > 0.2:
            findings.append(f"中度恶性肿瘤负荷 ({tumor_burden*100:.1f}%)")
        elif tumor_burden > 0.05:
            findings.append(f"低度恶性肿瘤负荷 ({tumor_burden*100:.1f}%)")
        else:
            findings.append("未见明显恶性肿瘤细胞")

        if total_cells > 0:
            findings.append(f"共分析 {total_cells:,} 个细胞")
            findings.append(f"检出肿瘤细胞 {tumor_cells:,} 个")

        spatial_dist = statistics.get('spatial_distribution', {})
        if spatial_dist:
            tumor_center = spatial_dist.get('tumor_center', [0, 0])
            if tumor_center != [0, 0]:
                findings.append(f"肿瘤细胞主要集中在坐标 ({tumor_center[0]:.0f}, {tumor_center[1]:.0f}) 附近")

        return findings

    def _generate_recommendations(self, statistics: Dict[str, Any]) -> List[str]:
        """生成诊断建议"""
        recommendations = []

        tumor_burden = statistics.get('tumor_burden', 0)
        avg_confidence = statistics.get('avg_confidence', 0)
        high_risk_cells = statistics.get('high_risk_cells', 0)

        if tumor_burden > 0.3:
            recommendations.extend([
                "建议进行进一步的病理分级评估",
                "考虑进行免疫组化检测以确认肿瘤类型",
                "建议制定积极的治疗方案"
            ])
        elif tumor_burden > 0.1:
            recommendations.extend([
                "建议定期随访监测",
                "考虑进行分子病理学检测",
                "评估手术或放疗的必要性"
            ])
        else:
            recommendations.extend([
                "建议定期复查",
                "保持观察，暂不需积极治疗"
            ])

        if avg_confidence < 0.7:
            recommendations.append("建议由资深病理医生复核诊断结果")

        if high_risk_cells > statistics.get('total_cells', 0) * 0.2:
            recommendations.append("存在较多高风险细胞，建议重点关注")

        recommendations.extend([
            "本报告为AI辅助诊断结果，仅供临床参考",
            "最终诊断请结合临床信息和其他检查结果"
        ])

        return recommendations

    def _generate_html_content(self, data: Dict[str, Any]) -> str:
        """生成HTML内容"""
        html_template = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f8f9fa;
            color: #333;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 0 20px rgba(0,0,0,0.1);
        }}
        .header {{
            text-align: center;
            border-bottom: 3px solid #007bff;
            padding-bottom: 20px;
            margin-bottom: 30px;
        }}
        .header h1 {{
            color: #007bff;
            margin: 0;
            font-size: 2.5em;
        }}
        .header .timestamp {{
            color: #666;
            font-size: 1.1em;
            margin-top: 10px;
        }}
        .section {{
            margin: 30px 0;
            padding: 20px;
            border: 1px solid #e9ecef;
            border-radius: 8px;
            background-color: #fafafa;
        }}
        .section h2 {{
            color: #007bff;
            border-bottom: 2px solid #007bff;
            padding-bottom: 10px;
            margin-top: 0;
        }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        .metric-card {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            text-align: center;
        }}
        .metric-value {{
            font-size: 2em;
            font-weight: bold;
            color: #007bff;
        }}
        .metric-label {{
            color: #666;
            margin-top: 5px;
        }}
        .risk-assessment {{
            background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
            padding: 25px;
            border-radius: 10px;
            margin: 20px 0;
            border-left: 5px solid {risk_color};
        }}
        .risk-level {{
            font-size: 1.8em;
            font-weight: bold;
            color: {risk_color};
            margin-bottom: 10px;
        }}
        .visualizations {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        .viz-card {{
            background: white;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        .viz-card img {{
            width: 100%;
            height: auto;
            display: block;
        }}
        .viz-card .caption {{
            padding: 15px;
            background: #f8f9fa;
            text-align: center;
            font-weight: bold;
        }}
        .findings-list, .recommendations-list {{
            list-style: none;
            padding: 0;
        }}
        .findings-list li, .recommendations-list li {{
            padding: 10px;
            margin: 5px 0;
            background: white;
            border-radius: 5px;
            border-left: 4px solid #007bff;
        }}
        .quality-score {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: white;
            padding: 20px;
            border-radius: 8px;
            margin: 15px 0;
        }}
        .score-circle {{
            width: 80px;
            height: 80px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.5em;
            font-weight: bold;
            color: white;
        }}
        .score-excellent {{ background: #28a745; }}
        .score-good {{ background: #17a2b8; }}
        .score-fair {{ background: #ffc107; color: #333; }}
        .score-poor {{ background: #dc3545; }}
        .footer {{
            text-align: center;
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid #e9ecef;
            color: #666;
        }}
        .stats-table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        .stats-table th, .stats-table td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        .stats-table th {{
            background-color: #007bff;
            color: white;
        }}
        .stats-table tr:nth-child(even) {{
            background-color: #f9f9f9;
        }}
        @media print {{
            body {{ padding: 0; }}
            .container {{ box-shadow: none; }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>{title}</h1>
            <div class="timestamp">生成时间: {generated_time}</div>
        </div>

        <!-- 诊断评估 -->
        <div class="section">
            <h2>🎯 诊断评估</h2>
            <div class="risk-assessment">
                <div class="risk-level">{diagnosis_assessment[risk_level]} 风险</div>
                <div><strong>肿瘤负荷:</strong> {diagnosis_assessment[tumor_burden_percentage]}</div>
                <div><strong>分析细胞数:</strong> {diagnosis_assessment[total_analyzed_cells]:,}</div>
                <div><strong>高风险细胞比例:</strong> {diagnosis_assessment[high_risk_percentage]}</div>
                <div><strong>分析置信度:</strong> {diagnosis_assessment[analysis_confidence]}</div>
            </div>

            <div class="quality-score">
                <div>
                    <h3>分析质量评分</h3>
                    <p>置信度: {diagnosis_assessment[quality_score][components][confidence]} |
                       高置信度比例: {diagnosis_assessment[quality_score][components][high_conf_ratio]} |
                       分析细胞数: {diagnosis_assessment[quality_score][components][cell_count]:,}</p>
                </div>
                <div class="score-circle score-{quality_score_level}">{diagnosis_assessment[quality_score][score]}</div>
            </div>
        </div>

        <!-- 统计指标 -->
        <div class="section">
            <h2>📊 统计指标</h2>
            <div class="metrics-grid">
                <div class="metric-card">
                    <div class="metric-value">{statistics[total_cells]:,}</div>
                    <div class="metric-label">总细胞数</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{statistics[tumor_cells]:,}</div>
                    <div class="metric-label">肿瘤细胞</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{statistics[normal_cells]:,}</div>
                    <div class="metric-label">正常细胞</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">{statistics[tumor_burden]:.2%}</div>
                    <div class="metric-label">肿瘤负荷</div>
                </div>
            </div>

            <table class="stats-table">
                <tr>
                    <th>指标</th>
                    <th>数值</th>
                    <th>说明</th>
                </tr>
                <tr>
                    <td>平均置信度</td>
                    <td>{statistics[avg_confidence]:.3f}</td>
                    <td>模型对预测结果的置信程度</td>
                </tr>
                <tr>
                    <td>高置信度预测比例</td>
                    <td>{statistics[high_confidence_ratio]:.1%}</td>
                    <td>置信度 > 0.8 的预测比例</td>
                </tr>
                <tr>
                    <td>平均肿瘤概率</td>
                    <td>{statistics[avg_tumor_probability]:.3f}</td>
                    <td>所有细胞的平均肿瘤概率</td>
                </tr>
                <tr>
                    <td>高风险细胞数</td>
                    <td>{statistics[high_risk_cells]:,}</td>
                    <td>肿瘤概率 > 0.7 的细胞数</td>
                </tr>
            </table>
        </div>

        <!-- 可视化结果 -->
        <div class="section">
            <h2>🔥 可视化结果</h2>
            <div class="visualizations">
                <!-- 密度热力图 -->
                <div class="viz-card">
                    {density_heatmap_img}
                    <div class="caption">肿瘤细胞密度热力图</div>
                </div>
                <!-- 概率热力图 -->
                <div class="viz-card">
                    {probability_heatmap_img}
                    <div class="caption">肿瘤概率分布热力图</div>
                </div>
            </div>
        </div>

        <!-- 关键发现 -->
        <div class="section">
            <h2>🔍 关键发现</h2>
            <ul class="findings-list">
                {key_findings}
            </ul>
        </div>

        <!-- 诊断建议 -->
        <div class="section">
            <h2>💡 诊断建议</h2>
            <ul class="recommendations-list">
                {recommendations}
            </ul>
        </div>

        <!-- 训练历史 -->
        {training_history_section}

        <div class="footer">
            <p>🤖 本报告由AI辅助诊断系统生成 | 仅供临床参考</p>
            <p>⚠️ 最终诊断请由专业病理医生确认</p>
        </div>
    </div>
</body>
</html>
        """

        # 准备数据替换
        replacements = {
            'title': data['title'],
            'generated_time': data['generated_time'],
            'risk_color': data['diagnosis_assessment']['risk_color'],
            'quality_score_level': data['diagnosis_assessment']['quality_score']['level'].lower(),
            'statistics': data['statistics'],
            'diagnosis_assessment': data['diagnosis_assessment'],
            'density_heatmap_img': f'<img src="{data["visualizations"].get("density_overlay", "")}" alt="密度热力图">' if data["visualizations"].get("density_overlay") else '<p>密度热力图不可用</p>',
            'probability_heatmap_img': f'<img src="{data["visualizations"].get("probability_overlay", "")}" alt="概率热力图">' if data["visualizations"].get("probability_overlay") else '<p>概率热力图不可用</p>',
            'key_findings': '\n'.join([f'<li>📌 {finding}</li>' for finding in data['diagnosis_assessment']['key_findings']]),
            'recommendations': '\n'.join([f'<li>💊 {rec}</li>' for rec in data['recommendations']]),
            'training_history_section': self._generate_training_history_section(data['training_history'])
        }

        # 替换模板中的占位符
        html_content = html_template.format(**replacements)

        return html_content

    def _generate_training_history_section(self, training_history: List[Dict]) -> str:
        """生成训练历史部分"""
        if not training_history:
            return ""

        section = """
        <div class="section">
            <h2>📈 模型训练历史</h2>
            <table class="stats-table">
                <tr>
                    <th>训练时间</th>
                    <th>样本数</th>
                    <th>准确率</th>
                    <th>精确率</th>
                    <th>召回率</th>
                    <th>F1分数</th>
                </tr>
                {training_rows}
            </table>
        </div>
        """

        rows = []
        for entry in training_history[-10:]:  # 显示最近10次训练
            row = f"""
                <tr>
                    <td>{entry['timestamp'][:19].replace('T', ' ')}</td>
                    <td>{entry['n_samples']:,}</td>
                    <td>{entry['accuracy']:.3f}</td>
                    <td>{entry['precision']:.3f}</td>
                    <td>{entry['recall']:.3f}</td>
                    <td>{entry['f1_score']:.3f}</td>
                </tr>
            """
            rows.append(row)

        return section.format(training_rows=''.join(rows))

    def open_report_in_browser(self, report_path: str) -> bool:
        """在浏览器中打开报告"""
        try:
            import webbrowser
            webbrowser.open(f'file://{os.path.abspath(report_path)}')
            logger.info(f"Report opened in browser: {report_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to open report in browser: {e}")
            return False