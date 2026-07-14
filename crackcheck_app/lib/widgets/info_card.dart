import 'package:flutter/material.dart';
import '../theme/app_theme.dart';

/// A section label followed by a dark rounded content box -- matches the
/// "Confidence" / "Measurements" / "Recommendations" blocks in the reference
/// results screen.
class InfoCard extends StatelessWidget {
  final String label;
  final Widget child;

  const InfoCard({super.key, required this.label, required this.child});

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(label, style: Theme.of(context).textTheme.labelSmall),
        const SizedBox(height: 8),
        Container(
          width: double.infinity,
          padding: const EdgeInsets.all(16),
          decoration: BoxDecoration(
            color: AppColors.card,
            borderRadius: BorderRadius.circular(14),
          ),
          child: child,
        ),
      ],
    );
  }
}
