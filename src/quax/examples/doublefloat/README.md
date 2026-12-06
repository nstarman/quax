# Double-float32

Compensated float-float arrays: each element is an unevaluated sum `hi + lo` of
two float32s, giving about 14 decimal digits on hardware without fast float64.

See the docs page "Compensated float-float arithmetic" (`docs/float-float.md`)
for the design discussion, measurements and sharp bits.
