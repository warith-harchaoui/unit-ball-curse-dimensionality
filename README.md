# The Curse of Dimensionality — Volume of the Unit Ball

The volume of the Euclidean unit ball in *D* dimensions:

$$V_D = \frac{\pi^{\left\lfloor D/2 \right\rfloor}}{\Gamma\left(\frac{D}{2} + 1\right)}  $$

Volume peaks at *D = 5* (≈ 5.264) then rapidly collapses toward zero — a striking illustration of the curse of dimensionality.

![Unit Ball Volume](unit_ball_volume.png)



Bar chart of $V_D$ for $D = 1$ to $20$ with:
- Geometric insets for $D = 1$ (segment), $D = 2$ (disk), $D = 3$ (ball), $D = 4$ (onion of 3-balls)
- Closed-form LaTeX labels above each bar
- Peak dimension highlighted in orange

## Usage

```bash
pip install matplotlib numpy scipy
python unit_ball_volume.py
```

Outputs `unit_ball_volume.png`.


## Style

`_style.py` provides the shared matplotlib configuration (colour palette, Montserrat font, helpers for rounded bars, etc.).
