def get_planets():
    # planet(Name, DistanceFromSun, HasMoons).
    return {
        'mercury': {'distance': 57, 'has_moons': False},
        'venus': {'distance': 108, 'has_moons': False},
        'earth': {'distance': 149, 'has_moons': True},
        'mars': {'distance': 227, 'has_moons': True},
        'jupiter': {'distance': 778, 'has_moons': True}
    }

def has_moons(planet_name):
    planets = get_planets()
    if planet_name in planets:
        return planets[planet_name]['has_moons']
    return False

def closer_than_earth():
    planets = get_planets()
    earth_dist = planets['earth']['distance']
    
    closer_planets = []
    for name, data in planets.items():
        if data['distance'] < earth_dist:
            closer_planets.append(name)
            
    return closer_planets

if __name__ == "__main__":
    print(f"Planets closer than earth: {closer_than_earth()}")
