import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

/// CrackCheck design tokens -- matched directly to the Figma reference screens:
/// dark charcoal background, white/orange cracked wordmark, rounded dark cards
/// with chevron-style navigation rows, and a single orange pill CTA.
class AppColors {
  AppColors._();

  static const Color background = Color(0xFF232323); // splash / screen background
  static const Color card = Color(0xFF2E2E2E); // rounded card fill
  static const Color cardAlt = Color(0xFF333333); // icon chip fill inside cards

  static const Color textPrimary = Color(0xFFF5F5F5);
  static const Color textSecondary = Color(0xFFAFAFAF);
  static const Color hairline = Color(0xFF3D3D3D);

  static const Color orange = Color(0xFFF5A623); // "CHECK", CTA button, chevrons
  static const Color crackRed = Color(0xFFE23B3B); // annotated crack contour overlay

  // Severity semantics used on the results screen / history, if extended later.
  static const Color severityNormal = Color(0xFF3FA76B);
  static const Color severityMinor = Color(0xFFF5A623);
  static const Color severityMajor = Color(0xFFE23B3B);

  static Color severityColor(String prediction) {
    switch (prediction) {
      case 'Normal':
        return severityNormal;
      case 'Minor Crack':
        return severityMinor;
      case 'Major Crack':
        return severityMajor;
      default:
        return textSecondary;
    }
  }
}

class AppTheme {
  AppTheme._();

  static ThemeData get theme {
    final bodyFace = GoogleFonts.interTextTheme(ThemeData.dark().textTheme);

    return ThemeData(
      useMaterial3: true,
      brightness: Brightness.dark,
      scaffoldBackgroundColor: AppColors.background,
      colorScheme: ColorScheme.fromSeed(
        seedColor: AppColors.orange,
        brightness: Brightness.dark,
        primary: AppColors.orange,
        surface: AppColors.card,
      ),
      textTheme: bodyFace.copyWith(
        headlineMedium: bodyFace.headlineMedium?.copyWith(
          color: AppColors.textPrimary,
          fontWeight: FontWeight.w700,
        ),
        titleLarge: bodyFace.titleLarge?.copyWith(
          color: AppColors.textPrimary,
          fontWeight: FontWeight.w600,
        ),
        titleMedium: bodyFace.titleMedium?.copyWith(
          color: AppColors.textPrimary,
          fontWeight: FontWeight.w600,
        ),
        bodyLarge: bodyFace.bodyLarge?.copyWith(color: AppColors.textPrimary, height: 1.4),
        bodyMedium: bodyFace.bodyMedium?.copyWith(color: AppColors.textSecondary, height: 1.4),
        labelLarge: bodyFace.labelLarge?.copyWith(
          color: AppColors.textPrimary,
          fontWeight: FontWeight.w600,
        ),
        labelSmall: bodyFace.labelSmall?.copyWith(
          color: AppColors.textSecondary,
          letterSpacing: 0.6,
        ),
      ),
      appBarTheme: const AppBarTheme(
        backgroundColor: AppColors.background,
        surfaceTintColor: Colors.transparent,
        elevation: 0,
        centerTitle: false,
        iconTheme: IconThemeData(color: AppColors.textPrimary),
      ),
      elevatedButtonTheme: ElevatedButtonThemeData(
        style: ElevatedButton.styleFrom(
          backgroundColor: AppColors.orange,
          foregroundColor: Colors.black,
          padding: const EdgeInsets.symmetric(vertical: 16, horizontal: 24),
          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(28)),
          textStyle: bodyFace.labelLarge?.copyWith(
            color: Colors.black,
            fontWeight: FontWeight.w700,
            letterSpacing: 0.3,
          ),
        ),
      ),
      dividerTheme: const DividerThemeData(color: AppColors.hairline, thickness: 1),
    );
  }
}
