# 1. Confirm classes and labeling rules
- 5 classes: Motorcycle, Bicycle, Car, Bus, Truck
- The motorcycle bounding box should include rider
- label an image if a person viewing it alone can still recognize it as a motorcyle. If only a beam of light is visible and it is unclear whether is a vehicle or not, don't label it
- Vehicles are too small: Ignores bounding boxes with a height below a threshold (20px)