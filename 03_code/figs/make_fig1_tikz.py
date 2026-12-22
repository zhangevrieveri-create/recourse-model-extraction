"""1 (TikZ). a: , , , ; b: . 
 ( f(u) = Ai(u/l + a1)^2 / (l Ai'(a1)^2), l = 3c/(2|a1|); c), c . 
 : python make_fig1_tikz.py < > pdflatex fig1_schematic.tex
 : ( #A96F80, #655675)."""
import sys, os
import numpy as np
from scipy.special import airy, ai_zeros

out = sys.argv[1]
a1 = ai_zeros(1)[0][0]
aip = airy(a1)[1]
u = np.linspace(0, 3.6, 145)
ell = 3 / (2 * abs(a1))
fa = airy(u / ell + a1)[0] ** 2 / (ell * aip ** 2)
fh = 2 / np.pi * np.exp(-u ** 2 / np.pi)
uu = np.linspace(0, 40, 400001)
faa = airy(uu / ell + a1)[0] ** 2 / (ell * aip ** 2)
fhh = 2 / np.pi * np.exp(-uu ** 2 / np.pi)
tz = np.trapezoid
print("a1 =", a1, "| : ", tz(faa, uu), " ", tz(uu * faa, uu), "| : ", tz(fhh, uu), " ", tz(uu * fhh, uu))
co = lambda y: " ".join(f"({x:.3f},{v:.4f})" for x, v in zip(u, y))

TEX = r"""\documentclass[border=2pt]{standalone}
\usepackage{tikz,pgfplots}
\usepackage[scaled=0.92]{helvet}\renewcommand{\familydefault}{\sfdefault}
\usepackage{sansmath}\sansmath
\pgfplotsset{compat=1.17}
\usetikzlibrary{arrows.meta,calc}
\definecolor{ours}{HTML}{A96F80}\definecolor{halfn}{HTML}{655675}\definecolor{mist}{HTML}{E4DCEB}
\definecolor{ink}{HTML}{3A3A3A}
\begin{document}
\begin{tikzpicture}[font=\footnotesize, >={Stealth[length=4pt]}]
% ---------------- panel a
\begin{scope}
 \clip (0,0) rectangle (5.6,4.2);
 \fill[mist!55] (0,0) rectangle (5.6,4.2);
 \fill[white] (2.0,-0.2) -- (6.2,-0.2) -- (6.2,4.6) -- (4.4,4.6) -- cycle;
 \draw[ink, line width=0.9pt] (2.0,-0.2) -- (4.4,4.6);
\end{scope}
\draw[ink!60, line width=0.4pt] (0,0) rectangle (5.6,4.2);
\node[anchor=north west, ink] at (0.08,4.12) {rejected};
\node[anchor=south east, ink] at (5.52,0.08) {approved};
\node[anchor=south, ink, rotate=63.4] at (3.50,2.98) {decision boundary};
% (1,2)/sqrt5, (2,-1)/sqrt5
\coordinate (x) at (0.95,2.90);
\coordinate (xs) at ($(x)+(2.08,-1.04)$);
\coordinate (xu) at ($(xs)+(0.72,-0.36)$);
\coordinate (xt) at ($(xu)+(0.31,0.63)$);
\draw[ink, densely dashed, line width=0.5pt] (x) -- (xs);
\draw[ours, line width=0.9pt, ->] (xs) -- (xu);
\draw[ours, line width=0.5pt, densely dotted] (xu) -- (xt);
\fill[ink] (x) circle (1.6pt) node[above=1pt] {applicant $x$};
\fill[halfn] (xs) circle (1.6pt);
\node[halfn, anchor=north east, align=right, inner sep=1pt] at ($(xs)+(-0.22,-0.16)$) {exact recourse $x^{*}$};
\fill[ours] (xt) circle (1.8pt) node[right=1pt, align=left] {released\\recourse $\tilde x$};
\node[ours, anchor=north, inner sep=2pt] at ($(xs)!0.55!(xu)+(-0.05,-0.08)$) {$u$};
\draw[ink, line width=0.4pt] ($(xs)+(-0.143,0.072)$) -- ($(xs)+(-0.071,0.215)$) -- ($(xs)+(0.072,0.143)$);
\node[anchor=south west, font=\footnotesize\bfseries] at (-0.05,4.22) {a};
% ---------------- panel b
\begin{axis}[at={(7.0cm,0cm)}, anchor=south west, width=6.2cm, height=4.95cm,
 xmin=0, xmax=3.6, ymin=0, ymax=1.0, axis lines=left, axis line style={ink!70, line width=0.4pt},
 tick style={ink!70}, tick label style={font=\scriptsize, ink}, xtick={0,1,2,3}, ytick={0,0.2,0.4,0.6,0.8,1.0},
 xlabel={distance beyond the boundary, $u/\bar c$}, ylabel={density}, label style={font=\footnotesize, ink},
 clip=false]
\addplot[halfn, line width=0.9pt] coordinates {%(H)s};
\addplot[ours, line width=1.3pt] coordinates {%(A)s};
\fill[halfn] (axis cs:0,0.6366) circle (1.6pt);
\fill[ours] (axis cs:0,0) circle (1.8pt);
\node[halfn, anchor=west, align=left, font=\scriptsize] at (axis cs:1.95,0.36) {resample until approved:\\positive at the boundary};
\node[ours, anchor=west, align=left, font=\scriptsize] at (axis cs:1.32,0.86) {one-sided Airy mechanism:\\zero at the boundary};
\node[anchor=south west, font=\footnotesize\bfseries] at (rel axis cs:-0.24,1.02) {b};
\end{axis}
\end{tikzpicture}
\end{document}"""
open(os.path.join(out, "fig1_schematic.tex"), "w").write(TEX.replace("%(H)s", co(fh)).replace("%(A)s", co(fa)))
print("written", os.path.join(out, "fig1_schematic.tex"))
