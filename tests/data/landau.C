// The Landau density of ROOT 6.40.04 on arm64, over every region of DENLAN.
void landau()
{
   for (int i = 0; i < 600; i++) {
      double x = i > 300 ? 15 + (i - 300) * 1.37 : -7 + 0.0731 * i;
      printf("%.17g %.17g\n", x, TMath::Landau(x));
   }
}
