import 'package:flutter/material.dart';
import '../theme/app_theme.dart';
import '../widgets/crackcheck_logo.dart';
import 'scan_action_screen.dart';

/// Splash screen -- matches the reference: centered wordmark, one-line
/// tagline, dark background. Auto-advances to the scan action screen after
/// a short beat so it reads as a real launch screen rather than a dead end.
class SplashScreen extends StatefulWidget {
  const SplashScreen({super.key});

  @override
  State<SplashScreen> createState() => _SplashScreenState();
}

class _SplashScreenState extends State<SplashScreen> {
  @override
  void initState() {
    super.initState();
    Future.delayed(const Duration(milliseconds: 1400), () {
      if (!mounted) return;
      Navigator.of(context).pushReplacement(
        MaterialPageRoute(builder: (_) => const ScanActionScreen()),
      );
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: AppColors.background,
      body: SafeArea(
        child: Center(
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 32),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                const CrackCheckLogo(fontSize: 34),
                const SizedBox(height: 18),
                Text(
                  'CrackCheck uses ResNet-18 and pixel-based image analysis '
                  'to detect wall cracks and estimate their visual severity.',
                  textAlign: TextAlign.center,
                  style: Theme.of(context).textTheme.bodyMedium,
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
