"""Convert measurements through a common base unit, or Celsius for temperatures."""
import math

# Each factor is the number of metres, kilograms or litres in one unit.
families = (
    {"mm": 0.001, "cm": 0.01, "m": 1, "km": 1000, "in": 0.0254, "ft": 0.3048, "mi": 1609.344},
    {"g": 0.001, "kg": 1, "oz": 0.028349523125, "lb": 0.45359237},
    {"mL": 0.001, "L": 1, "m3": 1000, "US gal": 3.785411784},
)
temperatures = {"C", "F", "K", "°C", "°F"}


def convert(value, source, target):
    for unit in (source, target):
        if not isinstance(unit, str) or not (unit in temperatures or any(unit in f for f in families)):
            raise ValueError(f"Unknown unit: {unit!r}")
    for factors in families:
        if source in factors and target in factors:
            return value * factors[source] / factors[target]
    if source in temperatures and target in temperatures:
        celsius = value
        if source in ("F", "°F"):
            celsius = (value - 32) * 5 / 9
        elif source == "K":
            celsius = value - 273.15
        if target in ("F", "°F"):
            return celsius * 9 / 5 + 32
        return celsius + 273.15 if target == "K" else celsius
    raise ValueError(f"Incompatible units: {source} and {target}")


if not isinstance(INPUT, dict) or not {"value", "from", "to"} <= INPUT.keys():
    raise ValueError("Expected an object with value, from and to")
value = INPUT["value"]
if type(value) not in (int, float) or not math.isfinite(value):
    raise ValueError("Expected a finite number for value")
result = convert(value, INPUT["from"], INPUT["to"])
if not math.isfinite(result):
    raise ValueError("Result is out of range")
output({"value": round(result, 3), "unit": INPUT["to"]})
