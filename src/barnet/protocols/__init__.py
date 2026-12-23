"""The two protocol layers (``design/05 §3``).

The **market protocol** decides who acts in a period and with whom; the **bilateral
protocol** decides what happens in the resulting **encounter**. Each layer has one
implementation so far (random proposer, one take-it-or-leave-it offer; D-T1), so neither
is an interface yet: the second implementation creates that seam.
"""
