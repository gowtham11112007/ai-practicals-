def get_dob(name):
    database = {
        'john': '1995-05-15',
        'mary': '1998-12-02',
        'peter': '2001-08-20',
        'alice': '1999-01-10'
    }
    return database.get(name)

def get_name(dob):
    database = {
        '1995-05-15': 'john',
        '1998-12-02': 'mary',
        '2001-08-20': 'peter',
        '1999-01-10': 'alice'
    }
    return database.get(dob)

if __name__ == "__main__":
    print(get_dob('mary'))
