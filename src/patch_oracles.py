fp = r'C:\Users\Pappu Bhatt\OneDrive\Desktop\dti-prediction\venv\Lib\site-packages\tdc\oracles.py'

content = open(fp).read()

# Add import at top
if 'import importlib.metadata' not in content:
    content = 'import importlib.metadata as _imeta\n' + content

# Fix the broken line
content = content.replace(
    'pkg_resources.get_distribution("scikit-learn").version',
    '_imeta.version("scikit-learn")'
)

open(fp, 'w').write(content)
print('patched')