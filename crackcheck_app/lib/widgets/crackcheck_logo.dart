import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

/// Recreates the app's "CRACKCHECK" wordmark: bold condensed "CRACK" in
/// off-white immediately followed by "CHECK" in the brand orange, matching
/// the two-tone lockup used on the splash and action screens.
class CrackCheckLogo extends StatelessWidget {
  final double fontSize;

  const CrackCheckLogo({super.key, this.fontSize = 40});

  @override
  Widget build(BuildContext context) {
    final style = GoogleFonts.archivoBlack(
      fontSize: fontSize,
      letterSpacing: 0.5,
      height: 1.0,
    );

    return RichText(
      text: TextSpan(
        children: [
          TextSpan(
            text: 'CRACK',
            style: style.copyWith(color: const Color(0xFFF2F2F2)),
          ),
          TextSpan(
            text: 'CHECK',
            style: style.copyWith(color: const Color(0xFFF5A623)),
          ),
        ],
      ),
    );
  }
}
