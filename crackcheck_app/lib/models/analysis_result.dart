/// Data model for the response returned by POST /analyze on the CrackCheck backend.
class AnalysisResult {
  final String prediction; // "Normal" | "Minor Crack" | "Major Crack"
  final double confidence; // 0.0 - 1.0
  final Map<String, double> probabilities;
  final String recommendation;
  final double? lengthPx;
  final double? widthPx;
  final double? areaPx;
  final String gradcamOverlayB64;
  final String? annotatedCrackB64;

  AnalysisResult({
    required this.prediction,
    required this.confidence,
    required this.probabilities,
    required this.recommendation,
    required this.lengthPx,
    required this.widthPx,
    required this.areaPx,
    required this.gradcamOverlayB64,
    required this.annotatedCrackB64,
  });

  bool get hasMeasurement => lengthPx != null && widthPx != null && areaPx != null;

  factory AnalysisResult.fromJson(Map<String, dynamic> json) {
    final rawProbs = Map<String, dynamic>.from(json['probabilities'] as Map);
    return AnalysisResult(
      prediction: json['prediction'] as String,
      confidence: (json['confidence'] as num).toDouble(),
      probabilities: rawProbs.map((k, v) => MapEntry(k, (v as num).toDouble())),
      recommendation: json['recommendation'] as String,
      lengthPx: (json['length_px'] as num?)?.toDouble(),
      widthPx: (json['width_px'] as num?)?.toDouble(),
      areaPx: (json['area_px'] as num?)?.toDouble(),
      gradcamOverlayB64: json['gradcam_overlay_b64'] as String,
      annotatedCrackB64: json['annotated_crack_b64'] as String?,
    );
  }
}
