def get_students():
    return {
        'alice': 'cs101',
        'bob': 'math202',
        'charlie': 'cs101'
    }

def get_teachers():
    return {
        'mr_smith': 'cs101',
        'mrs_jones': 'math202'
    }

def teaches(teacher_name):
    students = get_students()
    teachers = get_teachers()
    
    if teacher_name not in teachers:
        return []
        
    sub_code = teachers[teacher_name]
    
    taught_students = []
    for student_name, code in students.items():
        if code == sub_code:
            taught_students.append(student_name)
            
    return taught_students

if __name__ == "__main__":
    print(f"mr_smith teaches: {teaches('mr_smith')}")
