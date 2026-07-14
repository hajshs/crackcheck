import 'dart:convert';
import 'dart:io';
import 'package:flutter/material.dart';

import '../theme/app_theme.dart';
import '../models/analysis_result.dart';
import '../widgets/crackcheck_logo.dart';
import '../widgets/info_card.dart';
import 'scan_action_screen.dart';

/// Matches the reference results screen: wordmark, annotated image preview,
/// "Prediction : X" caption, then Confidence / Measurements / Recommendations
/// cards, and an orange "Re-analyze" pill button.
class ResultScreen extends StatelessWidget {
  final File imageFile;
  final AnalysisResult result;

  const ResultScreen({super.key, required this.imageFile, required this.result});

  @override
  Widget build(BuildContext context) {
    final textTheme = Theme.of(context).textTheme;
    final severityColor = AppColors.severityColor(result.prediction);

    // Prefer the OpenCV-annotated crack image (red contour) when available --
    // it's the most informative visual for Minor/Major predictions. Fall back
    // to the Grad-CAM overlay for Normal predictions, where there's no crack
    // contour to draw.
    final displayImageB64 = result.annotatedCrackB64 ?? result.gradcamOverlayB64;
    final displayImageBytes = base64Decode(displayImageB64);

    return Scaffold(
      backgroundColor: AppColors.background,
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.fromLTRB(24, 24, 24, 32),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.center,
            children: [
              const CrackCheckLogo(fontSize: 28),
              const SizedBox(height: 20),

              ClipRRect(
                borderRadius: BorderRadius.circular(16),
                child: Image.memory(
                  displayImageBytes,
                  width: double.infinity,
                  height: 220,
                  fit: BoxFit.cover,
                ),
              ),
              const SizedBox(height: 10),
              Text(
                'Prediction : ${result.prediction}',
                style: textTheme.titleLarge?.copyWith(color: severityColor),
              ),
              const SizedBox(height: 24),

              InfoCard(
                label: 'CONFIDENCE',
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        Text(
                          '${(result.confidence * 100).toStringAsFixed(1)}%',
                          style: textTheme.headlineMedium?.copyWith(color: severityColor),
                        ),
                        Icon(Icons.insights, color: severityColor),
                      ],
                    ),
                    const SizedBox(height: 12),
                    ...result.probabilities.entries.map(
                      (e) => Padding(
                        padding: const EdgeInsets.only(bottom: 6),
                        child: Row(
                          children: [
                            SizedBox(
                              width: 96,
                              child: Text(e.key, style: textTheme.bodyMedium),
                            ),
                            Expanded(
                              child: ClipRRect(
                                borderRadius: BorderRadius.circular(6),
                                child: LinearProgressIndicator(
                                  value: e.value,
                                  minHeight: 8,
                                  backgroundColor: AppColors.cardAlt,
                                  color: AppColors.severityColor(e.key),
                                ),
                              ),
                            ),
                            const SizedBox(width: 8),
                            SizedBox(
                              width: 40,
                              child: Text(
                                '${(e.value * 100).toStringAsFixed(0)}%',
                                style: textTheme.bodyMedium,
                                textAlign: TextAlign.right,
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 18),

              InfoCard(
                label: 'MEASUREMENTS',
                child: result.hasMeasurement
                    ? Row(
                        children: [
                          _MeasurementStat(label: 'Length', value: '${result.lengthPx!.toStringAsFixed(1)} px'),
                          _MeasurementStat(label: 'Width', value: '${result.widthPx!.toStringAsFixed(1)} px'),
                          _MeasurementStat(label: 'Area', value: '${result.areaPx!.toStringAsFixed(0)} px\u00b2'),
                        ],
                      )
                    : Text(
                        'No measurable crack geometry -- the wall was classified as Normal.',
                        style: textTheme.bodyMedium,
                      ),
              ),
              const SizedBox(height: 18),

              InfoCard(
                label: 'RECOMMENDATIONS',
                child: Text(result.recommendation, style: textTheme.bodyLarge),
              ),
              const SizedBox(height: 32),

              SizedBox(
                width: double.infinity,
                child: ElevatedButton(
                  onPressed: () {
                    Navigator.of(context).pushAndRemoveUntil(
                      MaterialPageRoute(builder: (_) => const ScanActionScreen()),
                      (route) => route.isFirst,
                    );
                  },
                  child: const Text('RE-ANALYZE'),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _MeasurementStat extends StatelessWidget {
  final String label;
  final String value;
  const _MeasurementStat({required this.label, required this.value});

  @override
  Widget build(BuildContext context) {
    final textTheme = Theme.of(context).textTheme;
    return Expanded(
      child: Column(
        children: [
          Text(value, style: textTheme.titleMedium?.copyWith(color: AppColors.orange)),
          const SizedBox(height: 4),
          Text(label, style: textTheme.bodyMedium),
        ],
      ),
    );
  }
}
