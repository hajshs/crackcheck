import 'dart:convert';
import 'dart:io';
import 'package:http/http.dart' as http;

import '../models/analysis_result.dart';

/// Thin HTTP client for the CrackCheck FastAPI backend.
///
/// baseUrl defaults to the Android-emulator alias for the host machine's
/// localhost (10.0.2.2). Update this if you're:
///   - testing on iOS simulator      -> 'http://localhost:8000'
///   - testing on a real device      -> 'http://<your-laptop-LAN-ip>:8000'
///   - hitting a deployed server     -> 'https://your-backend-domain.com'
///   - using ngrok for a live demo   -> 'https://xxxx.ngrok-free.app'
class ApiService {
  static const String baseUrl = 'http://192.168.1.17:8000';

  static const Duration _timeout = Duration(seconds: 60);

  /// Confirms the backend is reachable and the model loaded successfully.
  /// Returns true if status is "ok".
  static Future<bool> checkHealth() async {
    try {
      final uri = Uri.parse('$baseUrl/health');
      final response = await http.get(uri).timeout(_timeout);
      if (response.statusCode != 200) return false;
      final data = jsonDecode(response.body) as Map<String, dynamic>;
      return data['status'] == 'ok';
    } catch (_) {
      return false;
    }
  }

  /// Uploads a wall image and returns the full analysis result.
  /// Throws an [ApiException] with a user-facing message on failure.
  static Future<AnalysisResult> analyzeImage(File imageFile) async {
    final uri = Uri.parse('$baseUrl/analyze');

    try {
      final request = http.MultipartRequest('POST', uri)
        ..files.add(await http.MultipartFile.fromPath('file', imageFile.path));

      final streamedResponse = await request.send().timeout(_timeout);
      final response = await http.Response.fromStream(streamedResponse);

      if (response.statusCode == 200) {
        final json = jsonDecode(response.body) as Map<String, dynamic>;
        return AnalysisResult.fromJson(json);
      } else if (response.statusCode == 503) {
        throw ApiException(
          "The server couldn't reach the AI model. Ask whoever is hosting the "
          "backend to check the model file is in place.",
        );
      } else {
        final body = _tryDecodeDetail(response.body);
        throw ApiException(body ?? 'Analysis failed (status ${response.statusCode}).');
      }
    } on SocketException {
      throw ApiException(
        "Can't reach the CrackCheck server. Check that the backend is running "
        "and that this device is on the same network.",
      );
    } catch (e) {
      if (e is ApiException) rethrow;
      throw ApiException('Something went wrong while analyzing the image: $e');
    }
  }

  static String? _tryDecodeDetail(String body) {
    try {
      final json = jsonDecode(body) as Map<String, dynamic>;
      return json['detail'] as String?;
    } catch (_) {
      return null;
    }
  }
}

class ApiException implements Exception {
  final String message;
  ApiException(this.message);

  @override
  String toString() => message;
}
