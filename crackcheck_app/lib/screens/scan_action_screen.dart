import 'dart:io';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import '../theme/app_theme.dart';
import '../widgets/crackcheck_logo.dart';
import '../widgets/action_card.dart';
import '../services/api_service.dart';
import 'result_screen.dart';

/// Matches the reference "action" screen: wordmark + tagline up top, then two
/// rounded rows -- Take Photo / Upload Photo -- each with an icon chip and
/// an orange chevron.
class ScanActionScreen extends StatefulWidget {
  const ScanActionScreen({super.key});

  @override
  State<ScanActionScreen> createState() => _ScanActionScreenState();
}

class _ScanActionScreenState extends State<ScanActionScreen> {
  final ImagePicker _picker = ImagePicker();
  bool _isAnalyzing = false;

  Future<void> _pickAndAnalyze(ImageSource source) async {
    final XFile? picked = await _picker.pickImage(
      source: source,
      imageQuality: 90,
      maxWidth: 1600,
    );
    if (picked == null || !mounted) return;

    final imageFile = File(picked.path);
    setState(() => _isAnalyzing = true);

    try {
      final result = await ApiService.analyzeImage(imageFile);
      if (!mounted) return;
      Navigator.of(context).push(
        MaterialPageRoute(
          builder: (_) => ResultScreen(imageFile: imageFile, result: result),
        ),
      );
    } on ApiException catch (e) {
      if (!mounted) return;
      _showError(e.message);
    } catch (e) {
      if (!mounted) return;
      _showError('Unexpected error: $e');
    } finally {
      if (mounted) setState(() => _isAnalyzing = false);
    }
  }

  void _showError(String message) {
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(message),
        backgroundColor: AppColors.crackRed,
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final textTheme = Theme.of(context).textTheme;

    return Scaffold(
      backgroundColor: AppColors.background,
      body: SafeArea(
        child: Stack(
          children: [
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 32),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.center,
                children: [
                  const SizedBox(height: 24),
                  const CrackCheckLogo(fontSize: 32),
                  const SizedBox(height: 16),
                  Text(
                    'CrackCheck uses ResNet-18 and pixel-based image analysis '
                    'to detect wall cracks and estimate their visual severity.',
                    textAlign: TextAlign.center,
                    style: textTheme.bodyMedium,
                  ),
                  const SizedBox(height: 40),
                  ActionCard(
                    icon: Icons.camera_alt_outlined,
                    title: 'Take Photo',
                    subtitle: 'Open camera to capture',
                    onTap: _isAnalyzing ? () {} : () => _pickAndAnalyze(ImageSource.camera),
                  ),
                  const SizedBox(height: 14),
                  ActionCard(
                    icon: Icons.add_photo_alternate_outlined,
                    title: 'Upload Photo',
                    subtitle: 'Select from photos',
                    onTap: _isAnalyzing ? () {} : () => _pickAndAnalyze(ImageSource.gallery),
                  ),
                ],
              ),
            ),
            if (_isAnalyzing)
              Container(
                color: Colors.black.withValues(alpha: 0.6),
                child: Center(
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      const CircularProgressIndicator(color: AppColors.orange),
                      const SizedBox(height: 16),
                      Text('Analyzing wall image...', style: textTheme.bodyLarge),
                    ],
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }
}
