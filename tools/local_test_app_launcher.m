#import <Cocoa/Cocoa.h>
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int startupError(NSString *detail, BOOL worker) {
    fprintf(stderr, "%s\n", detail.UTF8String);
    if (!worker) {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
        NSAlert *alert = [NSAlert new];
        alert.messageText = @"PURE RGB 无法启动";
        alert.informativeText = detail;
        [alert runModal];
    }
    return 1;
}

int main(int argc, char **argv) {
    int (*pythonMain)(int, char **) = NULL;
    char **arguments = NULL;
    char *ownedExecutable = NULL;
    int argumentCount = 0;
    // Finish native configuration before Python starts. Py_BytesMain finalizes
    // the interpreter before returning; a pool spanning that call would later
    // release PyObjC objects which can no longer enter Python safely.
    @autoreleasepool {
        BOOL headroomCheck = argc == 3 && strcmp(argv[1], "-m") == 0 &&
            strcmp(argv[2], "pure_rgb.native_headroom_check") == 0;
        BOOL worker = headroomCheck || (argc >= 3 && strcmp(argv[1], "-m") == 0 &&
            (strcmp(argv[2], "pure_rgb.workflow_worker") == 0 ||
             strcmp(argv[2], "pure_rgb.live_worker") == 0 ||
             strcmp(argv[2], "pure_rgb.decode_prewarm") == 0));
        NSBundle *bundle = NSBundle.mainBundle;
        NSString *resources = bundle.resourcePath;
        NSDictionary *config = bundle.infoDictionary;
        NSString *workspace = config[@"PURE RGB Test Workspace"];
        NSString *deps = config[@"PURE RGB Python Dependencies"];
        NSString *source = [resources stringByAppendingPathComponent:@"Source"];
        NSString *runtime = [resources stringByAppendingPathComponent:@"Python"];
        NSString *libraryName = config[@"PURE RGB Python Library"];
        NSFileManager *files = NSFileManager.defaultManager;
        BOOL portable = [config[@"PURE RGB Portable"] boolValue];
        NSString *vendor = nil;
        if (portable) {
            NSString *support = [files URLsForDirectory:NSApplicationSupportDirectory
                                              inDomains:NSUserDomainMask].firstObject.path;
            workspace = [support stringByAppendingPathComponent:@"PURE RGB"];
            // Test automation may keep all preferences and worker caches in a
            // private directory. Normal launches retain the user's workspace.
            const char *testData = getenv("PURE_RGB_TEST_DATA_DIR");
            if ((headroomCheck || [config[@"PURE RGB Test Build"] boolValue]) && testData && testData[0] == '/') {
                workspace = [NSString stringWithUTF8String:testData];
            }
            deps = [resources stringByAppendingPathComponent:@"Packages"];
            vendor = [source stringByAppendingPathComponent:@"vendor"];
            if (!workspace || ![files createDirectoryAtPath:workspace withIntermediateDirectories:YES
                                                 attributes:nil error:NULL]) {
                return startupError(@"无法创建 PURE RGB 的应用数据目录。", worker);
            }
            setenv("PURE_RGB_BUNDLED_VENDOR", vendor.fileSystemRepresentation, 1);
        } else {
            vendor = [workspace stringByAppendingPathComponent:@"vendor"];
            unsetenv("PURE_RGB_BUNDLED_VENDOR");
        }
        if (!workspace.length || !deps.length || !resources.length || !libraryName.length ||
            ![files isReadableFileAtPath:[vendor stringByAppendingPathComponent:@"negpy/negpy/__init__.py"]] ||
            ![files isReadableFileAtPath:[deps stringByAppendingPathComponent:@"PyQt6"]] ||
            chdir(workspace.fileSystemRepresentation) != 0) {
            return startupError(portable ? @"应用运行资源缺失，请重新解压应用包。"
                : @"此应用使用构建时的 PURE RGB 源码目录及其运行依赖。请恢复该目录的位置，或在新位置重新构建。", worker);
        }
        NSString *packages = [NSString stringWithFormat:@"%@:%@", source, deps];
        setenv("PURE_RGB_TEST_WORKSPACE", workspace.fileSystemRepresentation, 1);
        setenv("PYTHONHOME", runtime.fileSystemRepresentation, 1);
        setenv("PYTHONPATH", packages.fileSystemRepresentation, 1);
        setenv("PYTHONSAFEPATH", "1", 1);
        setenv("PYTHONNOUSERSITE", "1", 1);
        setenv("PYTHONDONTWRITEBYTECODE", "1", 1);
        if (!getenv("PATH")) {
            setenv("PATH", "/usr/bin:/bin:/usr/sbin:/sbin", 1);
        }
        NSString *library = [runtime stringByAppendingPathComponent:libraryName];
        void *python = dlopen(library.fileSystemRepresentation, RTLD_NOW | RTLD_GLOBAL);
        if (!python) {
            return startupError([NSString stringWithFormat:@"无法加载打包的 Python 运行时。\n%s", dlerror()], worker);
        }
        pythonMain = dlsym(python, "Py_BytesMain");
        if (!pythonMain) {
            return startupError(@"打包的 Python 运行时缺少启动入口。", worker);
        }
        ownedExecutable = strdup(bundle.executablePath.fileSystemRepresentation);
        arguments = calloc((size_t)argc + 3, sizeof(char *));
        if (!ownedExecutable || !arguments) {
            free(ownedExecutable);
            free(arguments);
            return startupError(@"启动时无法分配内存。", worker);
        }
        arguments[0] = ownedExecutable;
        if (worker) {
            argumentCount = argc;
            for (int i = 1; i < argc; ++i) {
                arguments[i] = argv[i];
            }
        } else {
            arguments[1] = "-m";
            arguments[2] = "pure_rgb.workflow_launcher";
            argumentCount = 3;
            for (int i = 1; i < argc; ++i) {
                if (strncmp(argv[i], "-psn_", 5) != 0) {
                    arguments[argumentCount++] = argv[i];
                }
            }
        }
    }
    // Keep CPython's normal finally/atexit/worker cleanup. Only C-owned memory
    // remains here; no ARC objects or host autorelease pool outlive Python.
    int status = pythonMain(argumentCount, arguments);
    free(ownedExecutable);
    free(arguments);
    return status;
}
